"""Long continuation walks with checkpointed diagnostics (round 3b, K4).

Rounds 1 and 2 ran HNC for 10 to 40 steps, as a local perturbation. This
module runs one walk of up to ``WalkConfig.steps`` continuation steps from an
anchor, always measuring drift against the *anchor's* outputs (cumulative
drift, not step-to-step), and records diagnostics at fixed checkpoints.
Weights are never saved; only the numbers.

The walk stops early when held-out teacher MSE exceeds
``WalkConfig.degradation_budget`` or when the representation has stopped
moving (``saturation``): relative embedding change, CKA and affine R2 against
the anchor all changed by less than ``saturation_tol`` between two
consecutive checkpoints at or after step ``saturation_after``.

Diagnostics (``walk_diagnostics``) follow the round 3b standard set, on rows
disjoint from the steering rows: held-out teacher MSE; reconstruction MSE and
mask AUROC of the member's own outputs; linear CKA and affine R2 of the member
embedding on the anchor's (and the reverse); out-of-sample residual novelty
against the anchor; relative embedding and weight change; and the spectrum of
the decoder metric M = mean_x J(x)^T J(x), J = d output / d z. For linear
heads sqrt(eig M) are the head's singular values; for MLP heads they are the
root-mean-square decoder Jacobian singular values. Two head-collapse measures
use M: the share of the embedding change that lies along the anchor's weakest
output direction, and the share of the member's embedding variance that lies
in directions its own outputs barely see (singular value below
``invisible_threshold`` times the largest).
"""
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch.func import functional_call, jacrev, vmap
from sklearn.metrics import roc_auc_score

from .core import continuation_step, top_eigenvalue
from .objectives import linear_cka, logdet_gain, residual_novelty

CHECKPOINTS = (10, 25, 50, 100, 250, 500, 1000)


@dataclass
class WalkConfig:
    steps: int = 1000
    objective: str = 'residual'          # 'random' (objective None), 'residual' or 'logdet'
    accept: str = 'drift'                # 'objective' or 'drift' (core.continuation_step)
    damping: float = 1e-2                # fixed damping, used when relative_damping is None
    relative_damping: float = None       # damping = relative_damping * lambda_max(G)
    eigen_every: int = 10                # re-estimate lambda_max every this many steps
    power_iterations: int = 8
    cg_steps: int = 50
    step_size: float = 0.1
    restore_steps: int = 6
    tolerance: float = 1e-3              # on drift from the anchor teacher (mean sq / 2)
    degradation_budget: float = 1e-2     # stop when held-out teacher MSE exceeds this
    saturation_tol: float = 0.005
    saturation_after: int = 250
    checkpoints: tuple = CHECKPOINTS
    probe_at: tuple = (25, 100, 250, 500, 1000)
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def label(self):
        damp = (f'rel{self.relative_damping:g}' if self.relative_damping is not None
                else f'fix{self.damping:g}')
        acc = 'na' if self.objective == 'random' else self.accept
        return f'{self.objective}_{acc}_{damp}'


# ------------------------------------------------------------------ model plumbing

def split_functional(model, theta_like=None):
    """Return ``(theta, encode, decode)`` for a ``TabularEncoder``-style model.

    ``encode(theta, x)`` gives the embedding z and ``decode(theta, z)`` the
    concatenated reconstruction and mask outputs, both with the flat parameter
    layout of ``tabular.functional_model``.
    """
    specs = [(n, p.shape, p.numel()) for n, p in model.named_parameters()]
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])

    def params(t, prefix):
        out, offset = {}, 0
        for name, shape, n in specs:
            if name.startswith(prefix + '.'):
                out[name[len(prefix) + 1:]] = t[offset:offset + n].reshape(shape)
            offset += n
        return out

    def encode(t, x):
        return functional_call(model.backbone, params(t, 'backbone'), (x,))

    def decode(t, z):
        return torch.cat([functional_call(model.reconstruction, params(t, 'reconstruction'), (z,)),
                          functional_call(model.mask, params(t, 'mask'), (z,))], dim=-1)
    return theta, encode, decode


def decoder_metric(decode, theta, z):
    """M = mean over rows of J^T J with J = d decode / d z (embedding x embedding)."""
    f = lambda zi: decode(theta, zi.unsqueeze(0)).squeeze(0)  # noqa: E731
    jac = vmap(jacrev(f))(z)                     # rows x outputs x embedding
    return torch.einsum('roe,rof->ef', jac, jac) / len(z)


def spectrum_summary(m, invisible_threshold=1e-2):
    vals, vecs = torch.linalg.eigh(m.double())
    vals = vals.clamp_min(0).flip(0)
    vecs = vecs.flip(1)
    sv = vals.sqrt()
    p = vals / vals.sum().clamp_min(1e-300)
    eff = float(torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum()))
    return dict(singular_values=[float(v) for v in sv],
                effective_rank=eff,
                numerical_rank=int((sv > 1e-3 * sv[0]).sum()),
                weak_count=int((sv < invisible_threshold * sv[0]).sum()),
                condition=float(sv[0] / sv[-1].clamp_min(1e-300))), vecs, sv


def affine_r2(target, source):
    """OLS R2 of ``target`` on [``source``, 1] (total-variance weighted)."""
    x = np.c_[source, np.ones(len(source))]
    coef, *_ = np.linalg.lstsq(x, target, rcond=None)
    res = target - x @ coef
    return float(1 - res.var(0).sum() / target.var(0).sum())


@torch.no_grad()
def _auroc(mask, logits):
    m = mask.flatten().numpy()
    if m.all() or not m.any():
        return float('nan')
    return float(roc_auc_score(m, logits.flatten().numpy()))


# ------------------------------------------------------------------ diagnostics

class Diagnostics:
    """Per-walk diagnostic context: held-out rows and anchor references."""

    def __init__(self, model, theta0, hold, hold_corrupt, hold_mask, jac_rows=64,
                 invisible_threshold=1e-2):
        self.model = model
        self.theta0 = theta0.detach()
        _, self.encode, self.decode = split_functional(model)
        self.hold, self.hc, self.hmask = hold, hold_corrupt, hold_mask
        self.hx = torch.cat([hold, hold_corrupt])
        self.jac_rows = hold[:jac_rows]
        self.thr = invisible_threshold
        with torch.no_grad():
            self.teacher = self.output(self.theta0, self.hx)
            self.z0 = self.encode(self.theta0, hold)
        m0 = decoder_metric(self.decode, self.theta0, self.encode(self.theta0, self.jac_rows).detach())
        self.anchor_spec, self.anchor_vecs, _ = spectrum_summary(m0.detach(), self.thr)

    def output(self, theta, x):
        return self.decode(theta, self.encode(theta, x))

    def __call__(self, theta):
        theta = theta.detach()
        with torch.no_grad():
            pred = self.output(theta, self.hx)
            z1 = self.encode(theta, self.hold)
            n = len(self.hold)
            recon, logits = pred[n:].chunk(2, dim=1)
            out = dict(heldout_teacher_mse=float((pred - self.teacher).square().mean()),
                       reconstruction_mse=float((recon - self.hold).square().mean()),
                       mask_auroc=_auroc(self.hmask, logits),
                       cka=float(linear_cka(z1, self.z0)),
                       novelty_vs_anchor=float(residual_novelty(z1, self.z0)),
                       rel_embedding_change=float((z1 - self.z0).norm() / self.z0.norm()),
                       rel_weight_change=float((theta - self.theta0).norm() / self.theta0.norm()))
        a, b = z1.numpy().astype(np.float64), self.z0.numpy().astype(np.float64)
        out['affine_r2'] = affine_r2(a, b)
        out['affine_r2_reverse'] = affine_r2(b, a)
        m = decoder_metric(self.decode, theta, self.encode(theta, self.jac_rows).detach()).detach()
        spec, vecs, sv = spectrum_summary(m, self.thr)
        out['decoder'] = spec
        dz = (z1 - self.z0).double()
        energy = (dz @ self.anchor_vecs).square().sum(0)
        out['dz_share_anchor_weakest'] = float(energy[-1] / energy.sum().clamp_min(1e-300))
        zc = z1.double() - z1.double().mean(0)
        var = (zc @ vecs).square().sum(0)
        weak = sv < self.thr * sv[0]
        out['invisible_variance_share'] = float(var[weak].sum() / var.sum().clamp_min(1e-300))
        return out


# ------------------------------------------------------------------ the walk

def make_objective(name, encode, steer, z_anchor):
    if name == 'random':
        return None
    if name == 'residual':
        return lambda t: residual_novelty(encode(t, steer), z_anchor)
    if name == 'logdet':
        return lambda t: logdet_gain(encode(t, steer), z_anchor)
    raise ValueError(f'unknown objective {name!r}')


def run_walk(model, steer_clean, steer_inputs, diagnostics, cfg, *, probe=None, log=None,
             objective=None):
    """Walk from ``model``'s parameters; return a dict with per-checkpoint records.

    ``steer_inputs`` are the rows whose outputs are preserved (clean plus
    corrupted steering rows); ``steer_clean`` are the rows the steering
    objective reads. ``probe(theta)`` (optional) returns probe scores and is
    called at ``cfg.probe_at`` checkpoints. ``log`` is an optional callable
    for progress lines. ``objective`` (optional) is a steering objective of
    flat theta that replaces the one named by ``cfg.objective``.
    """
    theta0, encode, decode = split_functional(model)
    output = lambda v: decode(v, encode(v, steer_inputs))  # noqa: E731
    with torch.no_grad():
        target = output(theta0)
        z_anchor = encode(theta0, steer_clean)
    if objective is None:
        objective = make_objective(cfg.objective, encode, steer_clean, z_anchor)
    gen = torch.Generator().manual_seed(cfg.seed + 42)
    eigen_gen = torch.Generator().manual_seed(cfg.seed + 4243)
    theta = theta0.clone()
    damping, lam, vec = cfg.damping, None, None
    checkpoints = sorted(c for c in cfg.checkpoints if c <= cfg.steps)
    records = [dict(step=0, wall_time=0.0, **diagnostics(theta))]
    if probe is not None:
        records[0]['probe'] = probe(theta)
    window = dict(accepted=0, decreased=0, backtracks=0, eta=[], cg=[], lam=[], damping=[])
    totals = dict(accepted=0, decreased=0, backtracks=0)
    stop, wall, start = None, 0.0, time.perf_counter()
    for step in range(1, cfg.steps + 1):
        if cfg.relative_damping is not None and (lam is None or (step - 1) % cfg.eigen_every == 0):
            lam, vec = top_eigenvalue(output, theta, cfg.power_iterations, eigen_gen, vec)
            damping = cfg.relative_damping * max(lam, 1e-12)
        # The first step of a steered walk is random, as in every earlier driver
        # (the novelty gradient is zero at the anchor).
        obj = None if step == 1 else objective
        theta, info = continuation_step(
            theta, output, target, obj, damping=damping, step_size=cfg.step_size,
            cg_steps=cfg.cg_steps, restore_steps=cfg.restore_steps, tolerance=cfg.tolerance,
            generator=gen, diagnostics=True, accept=cfg.accept)
        window['accepted'] += bool(info['accepted'])
        window['decreased'] += bool(info.get('objective_decreased'))
        window['backtracks'] += int(info.get('backtracks', 0))
        window['eta'].append(info['step_size'])
        window['cg'].append(info.get('cg_relative_residual', float('nan')))
        window['damping'].append(damping)
        if lam is not None:
            window['lam'].append(lam)
        if step in checkpoints or step == cfg.steps:
            wall += time.perf_counter() - start
            rec = dict(step=step, wall_time=wall,
                       window_steps=len(window['eta']),
                       accepted=window['accepted'], objective_decreased=window['decreased'],
                       backtracks=window['backtracks'],
                       mean_step_size=float(np.mean(window['eta'])),
                       mean_cg_residual=float(np.nanmean(window['cg'])),
                       max_cg_residual=float(np.nanmax(window['cg'])),
                       mean_damping=float(np.mean(window['damping'])),
                       top_eigenvalue=float(np.mean(window['lam'])) if window['lam'] else None,
                       objective=info.get('objective'))
            for k in totals:
                totals[k] += window[k]
            rec.update(cumulative_accepted=totals['accepted'],
                       cumulative_objective_decreased=totals['decreased'],
                       cumulative_backtracks=totals['backtracks'])
            rec.update(diagnostics(theta))
            if probe is not None and step in cfg.probe_at:
                rec['probe'] = probe(theta)
            records.append(rec)
            if log is not None:
                log(f"{cfg.label()} step {step}: mse {rec['heldout_teacher_mse']:.2e} "
                    f"cka {rec['cka']:.3f} r2 {rec['affine_r2']:.3f} acc {rec['accepted']}/"
                    f"{rec['window_steps']} cg {rec['mean_cg_residual']:.2f} t {wall:.0f}s")
            window = dict(accepted=0, decreased=0, backtracks=0, eta=[], cg=[], lam=[], damping=[])
            if rec['heldout_teacher_mse'] > cfg.degradation_budget:
                stop = 'degradation'
            elif step >= cfg.saturation_after and len(records) >= 3 and _saturated(
                    records[-2], rec, cfg.saturation_tol):
                stop = 'saturation'
            if stop:
                if probe is not None and 'probe' not in rec:
                    rec['probe'] = probe(theta)
                break
            start = time.perf_counter()
    return dict(config=asdict(cfg), label=cfg.label(), stop=stop or 'budget',
                steps_run=records[-1]['step'], parameters=int(theta0.numel()),
                anchor_decoder=diagnostics.anchor_spec, records=records)


def _saturated(prev, cur, tol):
    keys = ('rel_embedding_change', 'cka', 'affine_r2')
    rel = abs(cur['rel_embedding_change'] - prev['rel_embedding_change']) / max(
        prev['rel_embedding_change'], 1e-12)
    return (rel < tol and abs(cur['cka'] - prev['cka']) < tol
            and abs(cur['affine_r2'] - prev['affine_r2']) < tol) and all(
                math.isfinite(cur[k]) for k in keys)


@torch.no_grad()
def pairwise_similarity(embeddings):
    """Pairwise linear CKA and affine R2 (both directions) between embedding arrays."""
    out = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            a, b = embeddings[i], embeddings[j]
            out.append(dict(i=i, j=j,
                            cka=float(linear_cka(torch.as_tensor(a), torch.as_tensor(b))),
                            affine_r2=affine_r2(a.astype(np.float64), b.astype(np.float64)),
                            affine_r2_reverse=affine_r2(b.astype(np.float64), a.astype(np.float64))))
    return out
