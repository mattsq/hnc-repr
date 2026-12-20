"""Loss-landscape geometry of tabular SSL encoders versus small image encoders (L1).

Question: does HNC fail on our tables because the landscape around a tabular
anchor is unlike the one Huang et al. (2026) describe? The paper's claims
(Sections 2, 3, 4 and 6) are: the Gauss-Newton spectrum at a trained network
has a few large eigenvalues and a broad near-zero bulk; the effective null
space (eigenvalues below ``mu_rel * lambda_1``, ``mu_rel = 1e-6`` in Section
6) is a large fraction of the parameters, growing with width and shrinking
with the number of outputs; solutions are mode-connected; and a walk that
changes the weights by about 1 % of their norm can make the representation
less similar to the anchor than independently trained models are.

This module builds a small model zoo that varies one factor at a time and
measures those quantities on each model with the same code:

* data: tables (california-housing, adult) or images (sklearn digits, 8x8);
* objective: VIME-style SSL (reconstruct and detect corrupted cells, the
  project's anchor) or supervised (cross-entropy / MSE on the label);
* architecture: the project's MLP (``c -> 64 -> 64 -> 16``), the F3 strong
  anchor (width 256, MLP heads) or a small CNN (digits only).

Every model's ``forward(x)`` returns ``(preserved_output, representation)``
with a 16-dimensional representation, so ``tabular.functional_model`` and
``core.continuation_step`` work unchanged. Everything here is float64.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.func import jvp, vjp

from .core import continuation_step, gauss_newton_matrix, output_kernel
from .objectives import linear_cka, residual_novelty
from .pretraining import PretrainConfig, make_encoder, pretrain_strong
from .projection_audit import affine_r2, non_affine_fraction
from .tabular import TabularEncoder, corrupt, functional_model

REP = 16
CORRUPTION = 0.3


# ------------------------------------------------------------------ data

@dataclass
class Data:
    name: str
    task: str            # 'classification' or 'regression'
    x: torch.Tensor      # encoded features, float64 (digits: 64 standardised pixels)
    y: torch.Tensor      # int64 classes or standardised float64 target
    classes: int         # number of supervised outputs (1 for regression)
    parts: tuple         # pretrain, steer, source_holdout, probe_train, probe_test

    @property
    def pool(self):
        return self.x[torch.as_tensor(self.parts[0])]


def load_data(name, seed=0):
    """Encoded table through the frozen manifest (digits included), split ``seed``."""
    from .datasets import encode, get_splits, load_table
    table = load_table(name)
    parts = get_splits(name, seed)
    x = encode(table, parts[0]).x.double()
    if table.task == 'classification':
        y = torch.as_tensor(np.asarray(table.y), dtype=torch.long)
        classes = int(y.max()) + 1
    else:
        y = torch.as_tensor(np.asarray(table.y), dtype=torch.float64)
        tr = y[torch.as_tensor(parts[0])]
        y = (y - tr.mean()) / tr.std()
        classes = 1
    return Data(name, table.task, x, y, classes, parts)


# ------------------------------------------------------------------ models

class SupMLP(nn.Module):
    """The project's MLP backbone (``c -> 64 -> 64 -> 16``) with a linear label head."""

    def __init__(self, columns, outputs, width=64):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(columns, width), nn.GELU(),
                                      nn.Linear(width, width), nn.GELU(),
                                      nn.Linear(width, REP))
        self.head = nn.Linear(REP, outputs)

    def forward(self, x):
        z = self.backbone(x)
        return self.head(z), z


class DigitsCNN(nn.Module):
    """Two 3x3 conv layers (8, 16 channels) on 8x8 digits, 2x2 average pool, linear to 16.

    ``kind='sup'``: linear head to the 10 class logits. ``kind='vime'``: linear
    reconstruction and mask heads over the 64 pixels, as ``TabularEncoder``.
    Takes flattened (n, 64) inputs, so it plugs into the tabular code.
    """

    def __init__(self, kind, outputs=10):
        super().__init__()
        self.kind = kind
        self.backbone = nn.Sequential(nn.Unflatten(1, (1, 8, 8)),
                                      nn.Conv2d(1, 8, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(8, 16, 3, padding=1), nn.GELU(),
                                      nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16 * 16, REP))
        if kind == 'sup':
            self.head = nn.Linear(REP, outputs)
        else:
            self.reconstruction = nn.Linear(REP, 64)
            self.mask = nn.Linear(REP, 64)

    def forward(self, x):
        z = self.backbone(x)
        if self.kind == 'sup':
            return self.head(z), z
        return torch.cat([self.reconstruction(z), self.mask(z)], dim=1), z


@dataclass(frozen=True)
class Spec:
    """One model in the zoo: dataset, objective (``vime``/``sup``) and architecture."""
    dataset: str
    objective: str       # 'vime' or 'sup'
    arch: str            # 'mlp', 'strong' or 'cnn'

    @property
    def name(self):
        return f'{self.dataset}:{self.objective}-{self.arch}'

    @property
    def slug(self):
        return self.name.replace(':', '__')


ZOO = (
    Spec('digits', 'vime', 'mlp'), Spec('digits', 'sup', 'mlp'),
    Spec('digits', 'vime', 'cnn'), Spec('digits', 'sup', 'cnn'),
    Spec('california-housing', 'vime', 'mlp'), Spec('california-housing', 'vime', 'strong'),
    Spec('california-housing', 'sup', 'mlp'),
    Spec('adult', 'vime', 'mlp'), Spec('adult', 'vime', 'strong'), Spec('adult', 'sup', 'mlp'),
)


def build(spec, data, seed):
    torch.manual_seed(seed)
    c = data.x.shape[1]
    if spec.arch == 'cnn':
        return DigitsCNN(spec.objective, data.classes)
    if spec.arch == 'strong':
        return make_encoder(c, 256, REP, 2, 'mlp')
    if spec.objective == 'vime':
        return TabularEncoder(c, 64, REP)
    return SupMLP(c, data.classes)


def vime_loss(out, x, mask):
    recon, logits = out.chunk(2, dim=1)
    return nn.functional.mse_loss(recon, x) + \
        nn.functional.binary_cross_entropy_with_logits(logits, mask.to(out.dtype))


def sup_loss(out, y, task):
    if task == 'classification':
        return nn.functional.cross_entropy(out, y)
    return nn.functional.mse_loss(out[:, 0], y)


def train(spec, data, seed, steps=4000, lr=1e-3, batch=128):
    """Train one zoo model on the pretraining partition; returns a float64 eval-mode model.

    The strong anchor uses the F3 recipe (``pretrain_strong``: up to 10,000
    steps, width 256, MLP heads, early stopping on SSL validation rows). Every
    other model: AdamW (weight decay 1e-2), cosine decay from ``lr`` to
    ``lr / 100`` over ``steps`` minibatches.
    """
    if spec.arch == 'strong':
        model, log = pretrain_strong(data.pool.float(), PretrainConfig(
            steps=10000, width=256, heads='mlp', seed=seed))
        return model.double().eval(), {'best_step': log['best_step'], 'val': log['val']}
    model = build(spec, data, seed).double()
    gen = torch.Generator().manual_seed(seed)
    idx = torch.as_tensor(data.parts[0])
    pool = data.x[idx]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    for _ in range(steps):
        b = torch.randint(len(idx), (batch,), generator=gen)
        loss = batch_loss(model, spec, data, pool[b], data.y[idx[b]], pool, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval(), {'steps': steps}


def batch_loss(model, spec, data, x, y, pool, gen):
    if spec.objective == 'vime':
        xc, mask = corrupt(x, pool, CORRUPTION, gen)
        return vime_loss(model(xc)[0], x, mask)
    return sup_loss(model(x)[0], y, data.task)


def loss_fn(spec, data, rows=2048, seed=123):
    """Training loss of a parameter vector on fixed pretraining rows (fixed corruption).

    Returns ``f(run, theta) -> scalar`` for mode-connectivity paths.
    """
    gen = torch.Generator().manual_seed(seed)
    idx = torch.as_tensor(data.parts[0])
    idx = idx[torch.randperm(len(idx), generator=gen)[:rows]]
    x, y = data.x[idx], data.y[idx]
    if spec.objective == 'vime':
        xc, mask = corrupt(x, data.pool, CORRUPTION, gen)

        def f(run, t):
            return vime_loss(run(t, xc)[0], x, mask)
    else:
        def f(run, t):
            return sup_loss(run(t, x)[0], y, data.task)
    return f


# ------------------------------------------------------------------ rows

@dataclass
class Rows:
    preserved: torch.Tensor   # inputs whose outputs are preserved (VIME: clean + corrupted)
    steer: torch.Tensor       # clean rows the steering objective reads
    held: torch.Tensor        # clean held-out rows for representation metrics
    held_in: torch.Tensor     # held-out inputs for output drift (VIME: clean + corrupted)


def make_rows(spec, data, n=256, seed=0, n_held=256):
    """``n`` preserved rows from the steering partition (VIME: n/2 clean + their corrupted copies)."""
    gen = torch.Generator().manual_seed(seed + 41)
    steer_idx = torch.as_tensor(data.parts[1])
    held_idx = torch.as_tensor(data.parts[2])[:n_held]
    held = data.x[held_idx]
    if spec.objective == 'vime':
        clean = data.x[steer_idx[:n // 2]]
        xc, _ = corrupt(clean, data.pool, CORRUPTION, gen)
        hc, _ = corrupt(held, data.pool, CORRUPTION, gen)
        return Rows(torch.cat([clean, xc]), clean, held, torch.cat([held, hc]))
    clean = data.x[steer_idx[:n]]
    return Rows(clean, clean, held, held)


# ------------------------------------------------------------------ spectrum

CUTOFFS = (1e-3, 1e-6, 1e-7)


class Curvature:
    """Exact Gauss-Newton spectrum of the preserved output at ``theta``.

    Uses the dense P x P matrix ``G = J.T J / N`` when P is the smaller side
    (P up to about 2e4) and the N x N output kernel ``K = J J.T / N`` otherwise;
    both have the same nonzero eigenvalues. ``null_project(v)`` removes the
    component of ``v`` in the span of eigenvectors above ``mu * lambda_1``.
    """

    def __init__(self, run, theta, inputs, chunk_rows=16):
        self.theta = theta.detach()
        self.P = theta.numel()
        self.out = lambda t: run(t, inputs)[0]  # noqa: E731
        y = self.out(self.theta)
        self.N = y.numel()
        self.mode = 'dense' if self.P <= self.N else 'kernel'
        if self.mode == 'dense':
            chunks = [(lambda t, lo=lo: run(t, inputs[lo:lo + chunk_rows])[0])
                      for lo in range(0, len(inputs), chunk_rows)]
            G, _ = gauss_newton_matrix(chunks, self.theta)
            w, V = torch.linalg.eigh(G.double())
            self.vectors = V
        else:
            K = output_kernel(self.out, self.theta) / self.N
            w, U = torch.linalg.eigh(K)
            self.vectors = U
        self.raw = w.clamp_min(0)
        nonzero = torch.zeros(self.P, dtype=torch.float64)
        k = min(self.P, len(w))
        nonzero[-k:] = self.raw[-k:]
        self.eigenvalues = torch.sort(nonzero, descending=True).values

    @property
    def lambda_max(self):
        return float(self.eigenvalues[0])

    def summary(self):
        lam = self.eigenvalues.numpy()
        l1 = lam[0]
        rep = {'parameters': self.P, 'preserved_outputs': self.N, 'mode': self.mode,
               'constraint_ratio': self.N / self.P, 'rank_bound_fraction': min(self.N, self.P) / self.P,
               'lambda_max': float(l1), 'trace_over_p': float(lam.sum() / self.P),
               'participation_ratio': float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-300)),
               'top10_trace_share': float(lam[:10].sum() / max(lam.sum(), 1e-300))}
        for mu in CUTOFFS:
            r = int((lam > mu * l1).sum())
            rep[f'rank_{mu:g}'] = r
            rep[f'null_fraction_{mu:g}'] = 1 - r / self.P
            rep[f'rank_saturation_{mu:g}'] = r / min(self.N, self.P)
        q = np.quantile(lam[: min(self.N, self.P)] / l1, [0.5, 0.9, 0.99]) if l1 > 0 else [0, 0, 0]
        rep['median_nonzero_over_max'], rep['p90_nonzero_over_max'], rep['p99_nonzero_over_max'] = \
            (float(v) for v in q)
        rep['log10_spectrum'] = [float(np.log10(max(v / l1, 1e-30)))
                                 for v in lam[np.unique(np.geomspace(1, min(self.N, self.P), 60).astype(int)) - 1]]
        rep['log10_spectrum_index'] = [int(i) for i in
                                       np.unique(np.geomspace(1, min(self.N, self.P), 60).astype(int))]
        return rep

    def null_project(self, v, mu):
        cut = mu * self.lambda_max
        keep = self.raw > cut
        B = self.vectors[:, keep]
        if self.mode == 'dense':
            return v - B @ (B.T @ v)
        # Right singular vectors W = J.T U S^-1/2 (with the 1/N scaling folded in).
        s = self.raw[keep] * self.N
        _, pullback = vjp(self.out, self.theta)
        jv = jvp(self.out, (self.theta,), (v,))[1].reshape(-1)
        coef = (B.T @ jv) / s
        back = pullback((B @ coef).reshape(self.out(self.theta).shape))[0]
        return v - back


# ------------------------------------------------------------------ tangent audit

def tangent_audit(run, curv, held, mu=1e-6, k=64, seed=0):
    """How much representation change survives the null constraint, and how much is affine.

    Draws ``k`` random unit directions and their null-space projections,
    pushes both through the representation Jacobian on ``held`` rows
    (``dZ = J_z v``), and reports: the ratio of representation motion per unit
    weight step (null over unconstrained), the share of ``dZ`` energy that is
    not an affine function of the anchor representation, and the effective
    dimension of the non-affine part across directions.
    """
    theta = curv.theta
    gen = torch.Generator().manual_seed(seed)
    rep = lambda t: run(t, held)[1]  # noqa: E731
    z0 = rep(theta).detach()
    rand, null = [], []
    for _ in range(k):
        v = torch.randn(curv.P, dtype=torch.float64, generator=gen)
        v = v / v.norm()
        u = curv.null_project(v, mu)
        rand.append(jvp(rep, (theta,), (v,))[1].detach())
        un = u.norm()
        null.append(jvp(rep, (theta,), (u / un.clamp_min(1e-300),))[1].detach() if un > 1e-12
                    else torch.zeros_like(z0))
    rand, null = torch.stack(rand), torch.stack(null)
    e_rand = rand.square().sum((1, 2)).mean()
    e_null = null.square().sum((1, 2)).mean()
    na_null, _ = non_affine_fraction(null, z0)
    na_rand, _ = non_affine_fraction(rand, z0)
    # Non-affine residual fields and their effective dimension across directions.
    x = torch.cat([z0, torch.ones(len(z0), 1, dtype=z0.dtype)], 1)
    q, _ = torch.linalg.qr(x)
    res = null - q @ (q.T @ null)
    s = torch.linalg.svdvals(res.reshape(k, -1))
    p = s ** 2 / (s ** 2).sum().clamp_min(1e-300)
    p = p[p > 0]
    return {'mu': mu, 'directions': k,
            'null_rep_motion_ratio': float(e_null / e_rand),
            'non_affine_fraction_null': float(na_null), 'non_affine_fraction_random': float(na_rand),
            'non_affine_motion_ratio': float(e_null * na_null / e_rand),
            'non_affine_effective_dim': float(torch.exp(-(p * p.log()).sum())),
            'rep_norm': float(z0.norm())}


# ------------------------------------------------------------------ mode connectivity

def interpolation_barrier(run, loss, a, b, points=21):
    ts = np.linspace(0, 1, points)
    with torch.no_grad():
        ls = [float(loss(run, (1 - t) * a + t * b)) for t in ts]
    return ls


def bezier_path(run, loss_batch, a, b, steps=1500, lr=1e-3, seed=0):
    """Quadratic Bezier curve between ``a`` and ``b`` (Garipov et al., 2018), midpoint trained."""
    gen = torch.Generator().manual_seed(seed)
    m = ((a + b) / 2).clone().requires_grad_(True)
    opt = torch.optim.Adam([m], lr=lr)
    for _ in range(steps):
        t = float(torch.rand(1, generator=gen))
        theta = (1 - t) ** 2 * a + 2 * t * (1 - t) * m + t ** 2 * b
        l = loss_batch(run, theta, gen)
        opt.zero_grad()
        l.backward()
        opt.step()
    return m.detach()


def bezier_losses(run, loss, a, m, b, points=21):
    ts = np.linspace(0, 1, points)
    with torch.no_grad():
        return [float(loss(run, (1 - t) ** 2 * a + 2 * t * (1 - t) * m + t ** 2 * b)) for t in ts]


def barrier_summary(losses, init_loss):
    """Barrier above the mean endpoint loss, also relative to (untrained loss - endpoint loss)."""
    ends = (losses[0] + losses[-1]) / 2
    barrier = max(losses) - ends
    return {'barrier': barrier, 'relative_barrier': barrier / max(init_loss - ends, 1e-12),
            'endpoint_loss': ends, 'init_loss': init_loss, 'losses': losses}


# ------------------------------------------------------------------ walks

def rep_metrics(run, theta, theta0, rows, out0, z0, classification):
    with torch.no_grad():
        out, _ = run(theta, rows.held_in)
        z = run(theta, rows.held)[1]
    mse = (out - out0).square().mean()
    r = {'weight_change': float((theta - theta0).norm() / theta0.norm()),
         'output_r2': float(1 - mse / out0.var(0).mean().clamp_min(1e-300)),
         'cka': float(linear_cka(z, z0)),
         'affine_r2': affine_r2(z, z0)}
    if classification:
        r['agreement'] = float((out.argmax(1) == out0.argmax(1)).double().mean())
    return r


def walk(run, theta0, rows, *, objective='random', steps=150, step_frac=2e-3, tol_rel=5e-3,
         relative_damping=1e-4, cg_steps=50, seed=0, every=10, classification=False):
    """A null-space walk with drift-only acceptance (paper Algorithm 1 style).

    ``objective``: ``'cka'`` ascends ``-linear CKA`` between the member's and
    the anchor's representation on the steering rows (the paper's kind of
    steering); ``'residual'`` ascends the share of the member's representation
    that is not linearly predictable from the anchor's (``residual_novelty``,
    the probe-visible kind); ``'random'`` takes a fresh random direction each
    step. The drift tolerance is ``tol_rel`` times half the
    mean output variance on the preserved rows (so ``output R^2 >= 1 - tol_rel``
    there), the step length ``step_frac * ||theta0||``.
    """
    theta0 = theta0.detach()
    out = lambda t: run(t, rows.preserved)[0]  # noqa: E731
    with torch.no_grad():
        target = out(theta0)
        zs0 = run(theta0, rows.steer)[1]
        out0 = run(theta0, rows.held_in)[0]
        z0 = run(theta0, rows.held)[1]
    tol = tol_rel * float(target.var(0).mean()) / 2
    fn = {'random': None,
          'cka': lambda t: -linear_cka(run(t, rows.steer)[1], zs0),
          'residual': lambda t: residual_novelty(run(t, rows.steer)[1], zs0)}[objective]
    gen = torch.Generator().manual_seed(seed)
    state = {'generator': torch.Generator().manual_seed(seed + 1)}
    theta = theta0.clone()
    trace = [{'step': 0, 'accepted': 0, **rep_metrics(run, theta, theta0, rows, out0, z0, classification)}]
    accepted = 0
    for step in range(1, steps + 1):
        theta, info = continuation_step(
            theta, out, target, fn, step_size=step_frac * float(theta0.norm()),
            cg_steps=cg_steps, relative_damping=relative_damping, tolerance=tol,
            accept='drift', generator=gen, state=state, restore_steps=6)
        accepted += int(info['accepted'])
        if step % every == 0 or step == steps:
            trace.append({'step': step, 'accepted': accepted,
                          **rep_metrics(run, theta, theta0, rows, out0, z0, classification)})
    return theta, {'tolerance': tol, 'tol_rel': tol_rel, 'trace': trace}


def reference_pair(run, a, b, rows):
    """Similarity of two independently trained solutions (the paper's yardstick)."""
    with torch.no_grad():
        za, zb = run(a, rows.held)[1], run(b, rows.held)[1]
    return {'cka': float(linear_cka(za, zb)),
            'affine_r2_b_on_a': affine_r2(zb, za), 'affine_r2_a_on_b': affine_r2(za, zb),
            'weight_distance': float((a - b).norm() / a.norm())}


def clone_model(model):
    return copy.deepcopy(model)


__all__ = ['Spec', 'ZOO', 'load_data', 'build', 'train', 'make_rows', 'Curvature', 'tangent_audit',
           'interpolation_barrier', 'bezier_path', 'bezier_losses', 'barrier_summary', 'walk',
           'reference_pair', 'loss_fn', 'functional_model', 'SupMLP', 'DigitsCNN']
