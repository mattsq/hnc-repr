"""R6: ways of adapting a pretrained source network with auxiliary labels.

Every method gets the same anchor (a ``latent_factors.TapNet`` trained on the
source tasks), the same auxiliary rows and labels, and the same preserved
function: the anchor's source outputs on the auxiliary rows, multiplied by
per-output ``scales`` (the curvature-anisotropy knob). Drift is reported in
relative units, ``relative_drift = sum((s*(f - f0))^2) / sum((s*f0)^2)``.

Methods that change the anchor's weights yield *candidates*: a parameter
vector plus metadata (method, hyperparameters, step, cumulative wall time).
A driver evaluates candidates and selects among them with auxiliary
validation data only.

* ``hnc_walk``: Hessian null-space continuation (``core.continuation_step``)
  with the auxiliary readout as steering objective, accept on drift.
  ``curvature=False`` replaces the curvature-aware projection by the raw
  objective gradient (same restoration and backtracking).
* ``finetune``: Adam on all weights plus a linear aux head (initialised by
  ridge, as in LP-FT) with a relative-drift penalty ``lam``; ``lam=0`` is plain
  auxiliary fine-tuning.
* ``augmented_lagrangian``: minimise the aux loss subject to relative drift
  <= ``eps`` with multiplier updates.
* ``frozen_adapter``: a linear bottleneck or a small MLP from the frozen
  anchor's concatenated layers to a ``rep``-dimensional embedding, trained on
  the aux labels (exact source preservation, extra inference branch).
"""
import time

import numpy as np
import torch
from torch import nn

from .core import continuation_step
from .latent_factors import flat, readout_score


def preserved_output(run, x_pres, scales):
    """``output(theta)``: flattened scaled source outputs on the preserved rows."""
    def output(theta):
        return (run(theta, x_pres)[0] * scales).flatten()
    return output


def relative_drift(out, ref, scales):
    """Relative drift of outputs ``out`` from ``ref`` (both rows x outputs) under ``scales``."""
    out, ref = torch.as_tensor(out), torch.as_tensor(ref)
    s = torch.as_tensor(scales, dtype=out.dtype)
    return float(((out - ref) * s).square().sum() / (ref * s).square().sum())


def _ridge_head(z, y, ridge=1e-2):
    """Least-squares linear head (weight, bias) of ``y`` on ``z`` (torch)."""
    zm, ym = z.mean(0, keepdim=True), y.mean(0, keepdim=True)
    zc = z - zm
    eye = torch.eye(z.shape[1], dtype=z.dtype)
    w = torch.linalg.solve(zc.T @ zc + ridge * len(z) * eye, zc.T @ (y - ym))
    return w.T.contiguous(), (ym - zm @ w).squeeze(0)


def hnc_walk(model, x_aux, y_aux, scales, *, steps=60, every=5, step_size=0.5,
             rel_tolerance=1e-2, curvature=True, relative_damping=1e-3, cg_steps=50,
             restore_steps=6, seed=0, log=None):
    """Yield ``(theta, meta)`` candidates along an aux-steered continuation walk.

    The objective is ``readout_score`` (cross-fitted ridge R^2) of the aux
    targets from the embedding on ``x_aux``. The walk tolerance is
    ``rel_tolerance`` in relative-drift units on the preserved rows.
    """
    theta, run = flat(model)
    scales = torch.as_tensor(scales, dtype=torch.float32)
    output = preserved_output(run, x_aux, scales)
    target = output(theta).detach()
    tolerance = rel_tolerance * float(target.square().sum()) / target.numel() / 2
    t_aux = torch.as_tensor(np.asarray(y_aux), dtype=torch.float32)
    t_aux = t_aux - t_aux.mean(0)

    def objective(th):
        return readout_score(run(th, x_aux)[1], t_aux)

    gen = torch.Generator().manual_seed(40_000 + seed)
    if curvature:
        solver = dict(relative_damping=relative_damping, precondition='jacobi',
                      cg_steps=cg_steps, state={'generator': gen})
    else:
        solver = dict(damping=1e12, cg_steps=2)  # direction = raw objective gradient
    label = 'hnc' if curvature else 'hnc_nocurv'
    meta = dict(method=label, step=0, step_size=step_size, rel_tolerance=rel_tolerance)
    elapsed = 0.0
    yield theta.clone(), {**meta, 'seconds': 0.0}
    for step in range(1, steps + 1):
        start = time.perf_counter()
        theta, info = continuation_step(theta, output, target, objective, step_size=step_size,
                                        restore_steps=restore_steps, tolerance=tolerance,
                                        accept='drift', generator=gen, **solver)
        elapsed += time.perf_counter() - start
        if log is not None:
            log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                        'cg_relative_residual', 'objective', 'backtracks', 'damping')})
        if step % every == 0 or step == steps:
            yield theta.clone(), {**meta, 'step': step, 'seconds': elapsed}


@torch.enable_grad()
def finetune(model, x_aux, y_aux, scales, *, lam=0.0, eps=None, steps=1500, every=100,
             lr=3e-4, batch=256, rho=None, dual_every=50, seed=0):
    """Yield candidates from fine-tuning with a drift penalty or augmented Lagrangian.

    ``eps=None``: loss = aux MSE + ``lam`` * relative drift (minibatch).
    ``eps`` set: augmented Lagrangian for relative drift <= ``eps``: loss =
    aux + mult * (D - eps) + rho / 2 * max(0, D - eps)^2, with
    ``mult <- max(0, mult + rho * (D_full - eps))`` every ``dual_every`` steps,
    D_full the relative drift on all preserved rows. ``rho`` defaults to 10 / eps.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(50_000 + seed)
    theta0, run = flat(model)
    scales = torch.as_tensor(scales, dtype=torch.float32)
    with torch.no_grad():
        ref = run(theta0, x_aux)[0]
        z0 = run(theta0, x_aux)[1]
    y = torch.as_tensor(np.asarray(y_aux), dtype=torch.float32)
    w, b = _ridge_head(z0, y)
    theta = theta0.clone().requires_grad_(True)
    head_w = w.clone().requires_grad_(True)
    head_b = b.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta, head_w, head_b], lr=lr)
    denom = (ref * scales).square().sum(1).mean()
    mult = 0.0
    rho = rho if rho is not None else (10.0 / eps if eps else 0.0)
    label = 'auglag' if eps is not None else ('auxft' if lam == 0 else 'distill')
    meta = dict(method=label, lam=lam, eps=eps, lr=lr)
    elapsed = 0.0
    yield theta0.clone(), {**meta, 'step': 0, 'seconds': 0.0}
    for step in range(1, steps + 1):
        start = time.perf_counter()
        idx = torch.randint(len(x_aux), (batch,), generator=gen)
        out, z = run(theta, x_aux[idx])
        aux = (z @ head_w.T + head_b - y[idx]).square().mean()
        d = ((out - ref[idx]) * scales).square().sum(1).mean() / denom
        if eps is None:
            loss = aux + lam * d
        else:
            loss = aux + mult * (d - eps) + rho / 2 * torch.clamp(d - eps, min=0).square()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if eps is not None and step % dual_every == 0:
            with torch.no_grad():
                full = relative_drift(run(theta, x_aux)[0], ref, scales)
            mult = max(0.0, mult + rho * (full - eps))
        elapsed += time.perf_counter() - start
        if step % every == 0 or step == steps:
            yield theta.detach().clone(), {**meta, 'step': step, 'seconds': elapsed,
                                           'multiplier': mult}


class Adapter(nn.Module):
    """Frozen-anchor adapter: concatenated anchor layers -> ``rep`` dims -> aux head."""

    def __init__(self, inputs, rep, outputs, hidden=0):
        super().__init__()
        if hidden:
            self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, rep))
        else:
            self.body = nn.Linear(inputs, rep)
        self.head = nn.Linear(rep, outputs)

    def forward(self, h):
        z = self.body(h)
        return self.head(z), z


@torch.enable_grad()
def frozen_adapter(h_aux, y_aux, rep, *, hidden=0, steps=3000, lr=1e-3, batch=256, seed=0,
                   weight_decay=1e-4):
    """Train an ``Adapter`` on frozen anchor features ``h_aux`` (numpy). Returns ``(adapter, info)``.

    Inputs are standardised; the adapter stores the statistics (``adapter.mu``,
    ``adapter.sd``) and ``embed(adapter, h)`` applies them.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    h = torch.as_tensor(np.asarray(h_aux), dtype=torch.float32)
    mu, sd = h.mean(0), h.std(0) + 1e-6
    h = (h - mu) / sd
    y = torch.as_tensor(np.asarray(y_aux), dtype=torch.float32)
    ad = Adapter(h.shape[1], rep, y.shape[1], hidden)
    opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=weight_decay)
    start = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(len(h), (batch,), generator=gen)
        loss = (ad(h[idx])[0] - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    ad.mu, ad.sd = mu, sd
    return ad.eval(), {'seconds': time.perf_counter() - start, 'final_loss': float(loss.detach())}


@torch.no_grad()
def embed(adapter, h):
    h = (torch.as_tensor(np.asarray(h), dtype=torch.float32) - adapter.mu) / adapter.sd
    return adapter(h)[1].numpy()
