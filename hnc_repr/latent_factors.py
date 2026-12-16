"""K2: a controlled latent-factor world for a positive test of HNC.

The world has four independent latent factors (s1, s2, s3 continuous; s4
categorical with four levels). Observed columns are a fixed random two-layer
network of the factors plus Gaussian noise, with a few pure-noise columns
appended. The source task depends on s1 only (its quartile, four classes).

Two anchors share one backbone (``TapNet``: ``depth`` GELU layers of ``width``
units with a tap after each, then a linear map to a ``rep``-dimensional
representation, which is the final tap):

* ``kind='supervised'``: a linear head to the source logits. The preserved
  function is those logits on the steering rows (low rank: 4 outputs a row).
* ``kind='vime'``: linear reconstruction and mask heads (VIME-style). The
  preserved function is both heads on clean and corrupted steering rows
  (2 x columns outputs a row), the restrictive control.

Readout steering (``readout_score``) is a cross-fitted ridge fit of a factor's
labels from the standardised representation on the steering rows. It uses
labels of the steered factor on the steering rows only; evaluation is on
disjoint rows.
"""
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from .core import continuation_step
from .objectives import linear_cka, residual_novelty
from .tabular import corrupt

FACTORS = ('s1', 's2', 's3', 's4')
# Downstream tasks: name -> (kind, factor expression). 'clf' tasks are class labels.
TASKS = {'s1_bin': 'clf', 's1': 'reg', 's2': 'reg', 's3': 'reg', 's4': 'clf', 's2s3': 'reg'}


def make_world(seed, n=20000, columns=32, noise_columns=4, hidden=64, noise=0.3, gain=4.0):
    """Return a dict with standardised ``x`` (n x (columns + noise_columns)), factors and tasks.

    Columns are standardised with statistics of the pretraining partition
    (``world_splits``), which the generator does not need to know about since
    the rows are exchangeable; the first 70 % of rows are used.
    """
    rng = np.random.default_rng(10_000 + seed)
    s1, s2, s3 = rng.normal(size=(3, n))
    s4 = rng.integers(0, 4, size=n)
    code = np.column_stack([s1, s2, s3, np.eye(4)[s4] - 0.25])
    w1 = rng.normal(size=(code.shape[1], hidden)) / np.sqrt(code.shape[1]) * gain
    b1 = rng.normal(size=hidden) * 0.5
    w2 = rng.normal(size=(hidden, columns)) / np.sqrt(hidden)
    signal = np.tanh(code @ w1 + b1) @ w2
    x = signal + noise * signal.std(0) * rng.normal(size=signal.shape)
    x = np.concatenate([x, rng.normal(size=(n, noise_columns))], axis=1)
    ref = x[: int(0.7 * n)]
    x = (x - ref.mean(0)) / ref.std(0)
    quart = np.quantile(s1, [0.25, 0.5, 0.75])
    tasks = {'s1_bin': np.searchsorted(quart, s1), 's1': s1, 's2': s2, 's3': s3, 's4': s4,
             's2s3': s2 * s3}
    return {'x': torch.tensor(x, dtype=torch.float32), 'factors': {'s1': s1, 's2': s2, 's3': s3,
            's4': s4}, 'tasks': tasks, 'source': tasks['s1_bin']}


def world_splits(n, seed, steering=512, heldout=2000, probe_pool=4000):
    """Row indices: pretrain (incl. steering rows), steering, held-out diagnostics, probe pool.

    Steering rows are a subset of the pretraining rows (as in the source paper,
    where the preserved function is evaluated on training inputs). Held-out and
    probe-pool rows are disjoint from both and from each other.
    """
    p = np.random.default_rng(20_000 + seed).permutation(n)
    pool = p[n - probe_pool:]
    hold = p[n - probe_pool - heldout: n - probe_pool]
    pretrain = p[: n - probe_pool - heldout]
    return {'pretrain': pretrain, 'steer': pretrain[:steering], 'heldout': hold, 'pool': pool}


class TapNet(nn.Module):
    def __init__(self, columns, width=256, depth=4, rep=64, kind='supervised', classes=4):
        super().__init__()
        if kind not in ('supervised', 'vime'):
            raise ValueError("kind must be 'supervised' or 'vime'")
        self.kind = kind
        self.blocks = nn.ModuleList([nn.Linear(columns if i == 0 else width, width)
                                     for i in range(depth)])
        self.rep = nn.Linear(width, rep)
        if kind == 'supervised':
            self.head = nn.Linear(rep, classes)
        else:
            self.reconstruction = nn.Linear(rep, columns)
            self.mask = nn.Linear(rep, columns)

    def forward(self, x, return_taps=False):
        taps = []
        h = x
        for layer in self.blocks:
            h = nn.functional.gelu(layer(h))
            taps.append(h)
        z = self.rep(h)
        taps.append(z)
        if self.kind == 'supervised':
            out = self.head(z)
        else:
            out = torch.cat([self.reconstruction(z), self.mask(z)], dim=1)
        return (out, z, taps) if return_taps else (out, z)

    def head_matrix(self):
        """Linear map from representation to outputs (rows = outputs)."""
        if self.kind == 'supervised':
            return self.head.weight
        return torch.cat([self.reconstruction.weight, self.mask.weight], dim=0)


def flat(model):
    """Flat parameter vector and ``run(theta, x, return_taps=False)``."""
    specs = [(name, p.shape, p.numel()) for name, p in model.named_parameters()]
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])

    def unflatten(t):
        params, offset = {}, 0
        for name, shape, k in specs:
            params[name] = t[offset:offset + k].reshape(shape)
            offset += k
        return params

    def run(t, x, return_taps=False):
        return functional_call(model, unflatten(t), (x,), {'return_taps': return_taps})

    run.unflatten = unflatten
    return theta, run


def load_theta(model, theta):
    """Copy a flat vector into ``model`` in place and return it."""
    params = flat(model)[1].unflatten(theta)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(params[name])
    return model


@torch.enable_grad()
def train_anchor(x, y=None, *, kind='supervised', width=256, depth=4, rep=64, steps=3000,
                 batch=256, lr=1e-3, seed=0, corruption=0.3, classes=4):
    """Train a ``TapNet``. ``y`` (class labels) is needed for ``kind='supervised'``.

    Returns ``(model, info)`` with the training wall time and final train loss.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TapNet(x.shape[1], width, depth, rep, kind, classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    yt = None if y is None else torch.as_tensor(np.asarray(y), dtype=torch.long)
    start = time.perf_counter()
    loss = torch.tensor(float('nan'))
    for _ in range(steps):
        idx = torch.randint(len(x), (min(batch, len(x)),), generator=gen)
        xb = x[idx]
        if kind == 'supervised':
            out, _ = model(xb)
            loss = nn.functional.cross_entropy(out, yt[idx])
        else:
            xc, mask = corrupt(xb, x, corruption, gen)
            out, _ = model(xc)
            recon, logits = out.chunk(2, dim=1)
            loss = (nn.functional.mse_loss(recon, xb)
                    + nn.functional.binary_cross_entropy_with_logits(logits, mask.float()))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval(), {'train_seconds': time.perf_counter() - start,
                          'final_loss': float(loss.detach())}


def preserved_inputs(model, x_steer, pool, seed, corruption=0.3):
    """Inputs on which the preserved function is evaluated.

    Supervised: the clean steering rows. VIME: clean rows stacked on one fixed
    corruption of them (as in the round 1/2 pilot).
    """
    if model.kind == 'supervised':
        return x_steer
    gen = torch.Generator().manual_seed(30_000 + seed)
    xc, _ = corrupt(x_steer, pool, corruption, gen)
    return torch.cat([x_steer, xc], dim=0)


def _standardise(z):
    return (z - z.mean(0, keepdim=True)) / z.std(0, keepdim=True).clamp_min(1e-6)


def targets(y, kind):
    """Float target matrix for ridge readouts: standardised values or centred one-hot."""
    y = np.asarray(y)
    if kind == 'clf':
        t = np.eye(int(y.max()) + 1)[y]
    else:
        t = ((y - y.mean()) / (y.std() or 1.0))[:, None]
    return torch.tensor(t - t.mean(0), dtype=torch.float32)


def readout_score(z, t, ridge=1e-1):
    """Cross-fitted ridge R^2 (two folds) of targets ``t`` from standardised ``z``.

    Higher is better. ``ridge`` is relative to the number of rows in a fold.
    Differentiable in ``z``.
    """
    n = z.shape[0]
    half = n // 2
    folds = (torch.arange(half), torch.arange(half, n))
    total, var = 0.0, 0.0
    for a, b in (folds, folds[::-1]):
        za, zb = z[a], z[b]
        mu, sd = za.mean(0, keepdim=True), za.std(0, keepdim=True).clamp_min(1e-6)
        za, zb = (za - mu) / sd, (zb - mu) / sd
        ta, tb = t[a], t[b]
        tm = ta.mean(0, keepdim=True)
        eye = torch.eye(za.shape[1], dtype=z.dtype)
        w = torch.linalg.solve(za.T @ za + ridge * len(a) * eye, za.T @ (ta - tm))
        pred = zb @ w + tm
        total = total + (pred - tb).square().sum()
        var = var + (tb - tb.mean(0, keepdim=True)).square().sum()
    return 1 - total / var


def make_objective(run, x_steer, spec, *, steer_targets=None, existing=None):
    """Steering objective of a flat theta from a spec string.

    * ``None`` / ``'random'``: no objective (random projected directions).
    * ``'readout:<task>'``: ``readout_score`` for that task.
    * ``'select:<up>:<down>'``: readout(up) minus readout(down).
    * ``'residual'`` / ``'logdet'``: novelty of the representation against
      ``existing`` (a fixed tensor of previous representations on the steering rows).
    """
    if spec in (None, 'random'):
        return None
    kind, *args = spec.split(':')
    if kind == 'readout':
        t = steer_targets[args[0]]
        return lambda th: readout_score(run(th, x_steer)[1], t)
    if kind == 'select':
        up, down = steer_targets[args[0]], steer_targets[args[1]]
        def objective(th):
            z = run(th, x_steer)[1]
            return readout_score(z, up) - readout_score(z, down)
        return objective
    if kind == 'residual':
        return lambda th: residual_novelty(run(th, x_steer)[1], existing)
    if kind == 'logdet':
        from .objectives import logdet_gain
        return lambda th: logdet_gain(run(th, x_steer)[1], existing)
    raise ValueError(f'unknown objective spec {spec!r}')


def walk(theta, output, target, objective, *, steps, checkpoints=(), generator=None,
         **solver):
    """Run ``steps`` continuation steps from ``theta``.

    Returns ``(final_theta, saved, log)``: ``saved`` maps each checkpoint step
    to a theta copy; ``log`` holds per-step acceptance, drift, step size, CG
    relative residual, backtracks and wall time.
    """
    saved, log = {}, []
    if 0 in checkpoints:
        saved[0] = theta.clone()
    for step in range(1, steps + 1):
        theta, info = continuation_step(theta, output, target, objective, generator=generator,
                                        diagnostics=True, **solver)
        log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                    'cg_relative_residual', 'cg_iterations', 'backtracks', 'wall_time',
                    'objective', 'objective_decreased', 'damping')})
        if step in checkpoints:
            saved[step] = theta.clone()
    return theta, saved, log


def affine_r2(target, source, ridge=1e-6):
    """R^2 of an OLS fit of ``target`` (n x p) on ``[source, 1]``, pooled over columns."""
    t = target - target.mean(0, keepdim=True)
    s = source - source.mean(0, keepdim=True)
    eye = torch.eye(s.shape[1], dtype=s.dtype)
    lam = ridge * s.square().sum() / s.shape[1]
    w = torch.linalg.solve(s.T @ s + lam * eye, s.T @ t)
    return float(1 - (t - s @ w).square().sum() / t.square().sum().clamp_min(1e-12))


def effective_rank(values):
    """Entropy effective rank of a vector of singular values."""
    p = values / values.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def compare(run, theta, reference, x, *, ref_run=None):
    """Per-tap similarity of ``theta`` against ``reference`` on rows ``x``.

    ``ref_run`` defaults to ``run`` (another model of the same architecture may
    be passed, e.g. an independently trained anchor). Returns per-tap linear
    CKA, affine R^2 (member on reference and reference on member), relative
    change and out-of-sample residual novelty of the final representation.
    """
    ref_run = ref_run or run
    out, _, taps = run(theta, x, return_taps=True)
    rout, _, rtaps = ref_run(reference, x, return_taps=True)
    rows = []
    for a, b in zip(taps, rtaps):
        same = a.shape == b.shape
        rows.append({'cka': float(linear_cka(a, b)), 'affine_r2': affine_r2(a, b),
                     'affine_r2_reverse': affine_r2(b, a),
                     'relative_change': float((a - b).norm() / b.norm()) if same else float('nan')})
    return {'taps': rows, 'output_mse': float((out - rout).square().mean() / 2),
            'novelty_final': float(residual_novelty(taps[-1], rtaps[-1]))}


@torch.no_grad()
def head_spectrum(run, theta):
    """Singular values of the linear head (representation to outputs) at ``theta``."""
    params = run.unflatten(theta)
    if 'head.weight' in params:
        w = params['head.weight']
    else:
        w = torch.cat([params['reconstruction.weight'], params['mask.weight']], dim=0)
    return torch.linalg.svdvals(w)
