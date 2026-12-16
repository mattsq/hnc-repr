"""Wide residual tabular encoders with narrow self-supervised outputs (round 3b, K3).

The round 1 and 2 anchors have a 16-dimensional embedding feeding full-rank
reconstruction and mask heads, so every embedding direction is pinned by the
preserved function (round 3b head-rank audit). This module removes that
constraint: a wide residual MLP backbone whose preserved output is a narrow
SSL output, with every block's output exposed as a probe tap.

Backbone: ``Linear(columns, width)`` then ``blocks`` pre-norm residual blocks
``h <- h + W2 GELU(W1 LayerNorm(h))`` (hidden width ``width``). The tap after
block ``k`` is the residual stream ``h`` after that block. A final LayerNorm
feeds the objective's head.

Objectives (``SSLConfig.objective``):

* ``'vime'``: MLP decoder ``LN -> Linear -> GELU -> Linear(2 * columns)``
  (reconstruction and mask logits) on a VIME-corrupted input (probability
  ``corruption``). Preserved output = decoder outputs on clean and corrupted rows.
* ``'vicreg'``: projector ``width -> width -> projector`` (32 by default) on two
  SCARF-style corrupted views (cells replaced by draws from the empirical
  marginal); VICReg loss (Bardes et al., 2022) with weights 25 / 25 / 1.
* ``'barlow'``: same projector; Barlow Twins loss (Zbontar et al., 2021) with
  off-diagonal weight ``1 / projector``.
* ``'scarf'``: same projector, L2-normalised, InfoNCE between a clean row and a
  corrupted view (Bahri et al., 2022; temperature 1, corruption 0.6).
* ``'random'``: the same architecture (VIME head) left at its seeded random
  initialisation; the random-feature floor.

``forward(x)`` returns ``(preserved_output, taps)`` where ``taps`` is the
concatenation of every block's output (``blocks * width`` columns), so
``tabular.functional_model`` and ``core.continuation_step`` work unchanged and
a member's taps can be read from the same call. ``tap_slices`` gives the
column range of each tap; ``tap(z, k)`` extracts one.
"""
import copy
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from .pretraining import PretrainConfig, _lr_lambda, ssl_split
from .tabular import corrupt

OBJECTIVES = ('vime', 'vicreg', 'barlow', 'scarf', 'random')
DEFAULT_CORRUPTION = {'vime': 0.3, 'vicreg': 0.3, 'barlow': 0.3, 'scarf': 0.6, 'random': 0.3}


@dataclass
class SSLConfig:
    """Architecture and objective; optimiser settings come from ``PretrainConfig``."""
    objective: str = 'vicreg'
    width: int = 256
    blocks: int = 4
    projector: int = 32          # narrow SSL output for vicreg, barlow and scarf
    corruption: float = None     # None: DEFAULT_CORRUPTION[objective]
    temperature: float = 1.0     # scarf
    vicreg_weights: tuple = (25.0, 25.0, 1.0)  # invariance, variance, covariance

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f'objective must be one of {OBJECTIVES}, got {self.objective!r}')
        if self.blocks < 1 or self.width < 1 or self.projector < 1:
            raise ValueError('width, blocks and projector must be positive')
        if self.corruption is None:
            self.corruption = DEFAULT_CORRUPTION[self.objective]
        self.vicreg_weights = tuple(self.vicreg_weights)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, h):
        return h + self.fc2(nn.functional.gelu(self.fc1(self.norm(h))))


class SSLEncoder(nn.Module):
    """Residual MLP backbone with per-block taps and one SSL head."""

    def __init__(self, columns, cfg=None):
        super().__init__()
        cfg = cfg or SSLConfig()
        self.cfg, self.columns = cfg, columns
        w = cfg.width
        self.stem = nn.Linear(columns, w)
        self.blocks = nn.ModuleList(ResidualBlock(w) for _ in range(cfg.blocks))
        self.final_norm = nn.LayerNorm(w)
        out = 2 * columns if cfg.objective in ('vime', 'random') else cfg.projector
        self.head = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, out))

    @property
    def tap_slices(self):
        w = self.cfg.width
        return [slice(k * w, (k + 1) * w) for k in range(self.cfg.blocks)]

    def forward(self, x):
        h = self.stem(x)
        taps = []
        for block in self.blocks:
            h = block(h)
            taps.append(h)
        out = self.head(self.final_norm(h))
        if self.cfg.objective == 'scarf':
            out = nn.functional.normalize(out, dim=1)
        return out, torch.cat(taps, dim=1)


def tap(z, k, width):
    """Columns of tap ``k`` (0-based block index) from a concatenated tap matrix."""
    return z[:, k * width:(k + 1) * width]


# ------------------------------------------------------------------ losses

def vicreg_loss(a, b, weights=(25.0, 25.0, 1.0), eps=1e-4):
    inv_w, var_w, cov_w = weights
    inv = nn.functional.mse_loss(a, b)

    def var_cov(z):
        z = z - z.mean(0)
        std = torch.sqrt(z.var(0) + eps)
        var = torch.relu(1 - std).mean()
        n, d = z.shape
        c = z.T @ z / max(n - 1, 1)
        off = c - torch.diag(torch.diag(c))
        return var, off.square().sum() / d

    va, ca = var_cov(a)
    vb, cb = var_cov(b)
    return inv_w * inv + var_w * (va + vb) + cov_w * (ca + cb)


def barlow_loss(a, b, off_weight=None, eps=1e-5):
    n, d = a.shape
    a = (a - a.mean(0)) / (a.std(0) + eps)
    b = (b - b.mean(0)) / (b.std(0) + eps)
    c = a.T @ b / n
    on = (torch.diagonal(c) - 1).square().sum()
    off = (c - torch.diag(torch.diagonal(c))).square().sum()
    return on + (1.0 / d if off_weight is None else off_weight) * off


def info_nce(h_clean, h_corrupt, temperature=1.0):
    logits = h_clean @ h_corrupt.T / temperature
    return nn.functional.cross_entropy(logits, torch.arange(len(h_clean)))


def views(x, pool, cfg, generator):
    """The SSL inputs for one batch: ``(input_a, input_b, mask)``.

    vime: (clean target, corrupted input, mask); vicreg and barlow: two
    independently corrupted views; scarf: (clean row, corrupted view).
    """
    if cfg.objective in ('vime', 'random'):
        xc, mask = corrupt(x, pool, cfg.corruption, generator)
        return x, xc, mask
    if cfg.objective == 'scarf':
        xc, _ = corrupt(x, pool, cfg.corruption, generator)
        return x, xc, None
    a, _ = corrupt(x, pool, cfg.corruption, generator)
    b, _ = corrupt(x, pool, cfg.corruption, generator)
    return a, b, None


def ssl_objective(model, a, b, mask):
    """The model's own training loss on one batch of views."""
    cfg = model.cfg
    if cfg.objective in ('vime', 'random'):
        out = model(b)[0]
        recon, logits = out.chunk(2, dim=1)
        return (nn.functional.mse_loss(recon, a)
                + nn.functional.binary_cross_entropy_with_logits(logits, mask.float()))
    ha, hb = model(a)[0], model(b)[0]
    if cfg.objective == 'vicreg':
        return vicreg_loss(ha, hb, cfg.vicreg_weights)
    if cfg.objective == 'barlow':
        return barlow_loss(ha, hb)
    return info_nce(ha, hb, cfg.temperature)


@torch.no_grad()
def ssl_validation(model, a, b, mask, batch=128):
    """Mean training loss over fixed validation views, in fixed chunks of ``batch`` rows.

    Batch-dependent losses (VICReg, Barlow, InfoNCE) are therefore comparable
    across models of one objective trained with the same ``batch``. A trailing
    chunk of fewer than 8 rows is dropped.
    """
    model.eval()
    losses, weights = [], []
    for s in range(0, len(a), batch):
        sl = slice(s, s + batch)
        if len(a[sl]) < 8:
            continue
        losses.append(float(ssl_objective(model, a[sl], b[sl], None if mask is None else mask[sl])))
        weights.append(len(a[sl]))
    return float(np.dot(losses, weights) / np.sum(weights))


# ------------------------------------------------------------------ pretraining

def build_encoder(columns, cfg, seed):
    torch.manual_seed(seed)
    return SSLEncoder(columns, cfg)


@torch.enable_grad()
def pretrain_ssl(pool, ssl=None, cfg=None, **overrides):
    """Pretrain an ``SSLEncoder`` on ``pool``; returns ``(model, log)``.

    Optimiser, schedule, early stopping on an SSL validation split of the
    pretraining partition, and the wall-clock budget follow
    ``pretraining.pretrain_strong``; ``cfg.width``, ``cfg.embedding``,
    ``cfg.depth``, ``cfg.heads``, ``cfg.corruption`` and ``cfg.balanced_mask``
    are ignored (architecture and corruption come from ``ssl``). The
    ``random`` objective returns the seeded initialisation untrained.
    """
    ssl = ssl or SSLConfig()
    cfg = PretrainConfig(**{**asdict(cfg or PretrainConfig()), **overrides})
    start = time.perf_counter()
    model = build_encoder(pool.shape[1], ssl, cfg.seed)
    base = {'ssl': asdict(ssl), 'config': asdict(cfg), 'parameters': int(sum(
        p.numel() for p in model.parameters()))}
    if ssl.objective == 'random':
        return model.eval(), {**base, 'best_step': 0, 'last_step': 0, 'history': [],
                              'wall_time': time.perf_counter() - start, 'val': None}
    gen = torch.Generator().manual_seed(cfg.seed)
    tr_idx, va_idx = ssl_split(len(pool), cfg.val_fraction, cfg.seed)
    train = pool[torch.as_tensor(tr_idx)]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    validate = len(va_idx) > 0
    if validate:
        vgen = torch.Generator().manual_seed(cfg.seed + 977)
        val = views(pool[torch.as_tensor(va_idx)], train, ssl, vgen)
    every = cfg.resolved_eval_every()
    best, best_state, best_step, bad, history, step = float('inf'), None, 0, 0, [], 0
    for step in range(1, cfg.steps + 1):
        model.train()
        x = train[torch.randint(len(train), (min(cfg.batch, len(train)),), generator=gen)]
        loss = ssl_objective(model, *views(x, train, ssl, gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        out_of_time = cfg.max_seconds > 0 and time.perf_counter() - start >= cfg.max_seconds
        if validate and (step % every == 0 or step == cfg.steps or out_of_time):
            v = ssl_validation(model, *val, batch=cfg.batch)
            history.append({'step': step, 'loss': v})
            if not np.isfinite(best) or v < best - cfg.min_delta * abs(best):
                best, best_step, bad = v, step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if out_of_time:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_step = step
    model.eval()
    return model, {**base, 'ssl_train_rows': len(tr_idx), 'ssl_val_rows': len(va_idx),
                   'best_step': best_step, 'last_step': step, 'stopped_early': step < cfg.steps,
                   'history': history, 'wall_time': time.perf_counter() - start,
                   'val': ssl_validation(model, *val, batch=cfg.batch) if validate else None}


def preserved_rows(rows, pool, ssl, generator):
    """Rows whose head outputs HNC preserves: ``rows`` and one frozen corrupted copy.

    For VIME the outputs are the decoder's reconstruction and mask logits on
    each row; for the joint-embedding objectives they are the projector
    outputs the SSL loss compares.
    """
    corrupted, _ = corrupt(rows, pool, ssl.corruption, generator)
    return torch.cat([rows, corrupted])


# ------------------------------------------------------------------ diagnostics

def effective_rank(z, eps=1e-12):
    """exp(entropy) of the normalised singular-value spectrum of centred ``z``."""
    z = torch.as_tensor(np.asarray(z), dtype=torch.float64)
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum().clamp_min(eps)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def decoder_jacobian_rank(model, theta, run, x, k=None, rows=64, threshold=1e-3):
    """Rank of the head's Jacobian with respect to the last tap, averaged over rows.

    Uses the parameters ``theta`` through ``run`` only to read the last tap;
    the head is evaluated on the model with ``theta`` loaded. Returns the mean
    effective rank and the mean count of singular values above
    ``threshold * largest``.
    """
    from torch.func import functional_call, jacrev, vmap
    names = [n for n, _ in model.named_parameters()]
    shapes = [p.shape for p in model.parameters()]
    params, offset = {}, 0
    for n, s in zip(names, shapes):
        c = int(np.prod(s))
        params[n] = theta[offset:offset + c].reshape(s)
        offset += c
    width = model.cfg.width
    with torch.no_grad():
        h = run(theta, x[:rows])[1][:, -width:]
    norm_w, norm_b = params['final_norm.weight'], params['final_norm.bias']
    head_params = {n.split('.', 1)[1]: v for n, v in params.items() if n.startswith('head.')}

    def f(hrow):
        u = nn.functional.layer_norm(hrow, (width,), norm_w, norm_b)
        out = functional_call(model.head, head_params, (u,))
        if model.cfg.objective == 'scarf':
            out = nn.functional.normalize(out, dim=-1)
        return out
    with torch.no_grad():
        jac = vmap(jacrev(f))(h)                      # rows x outputs x width
        s = torch.linalg.svdvals(jac)                 # rows x min(outputs, width)
    p = s / s.sum(1, keepdim=True).clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-30).log()).sum(1)
    above = (s > threshold * s[:, :1]).sum(1).float()
    return {'jacobian_effective_rank': float(ent.exp().mean()),
            'jacobian_rank': float(above.mean()), 'jacobian_max_rank': int(s.shape[1])}


def affine_r2(member, anchor, fit_rows, eval_rows, ridge=1e-6):
    """R² of ``member`` features predicted affinely from ``anchor`` features.

    Fitted on ``fit_rows`` and scored on ``eval_rows`` (index arrays into the
    feature matrices); total variance pooled over member columns.
    """
    a = np.hstack([anchor, np.ones((len(anchor), 1))])
    af, ae = a[fit_rows], a[eval_rows]
    mf, me = member[fit_rows], member[eval_rows]
    reg = ridge * np.trace(af.T @ af) / af.shape[1] * np.eye(af.shape[1])
    w = np.linalg.solve(af.T @ af + reg, af.T @ mf)
    resid = ((me - ae @ w) ** 2).sum()
    total = ((me - me.mean(0)) ** 2).sum()
    return float(1 - resid / total) if total > 0 else float('nan')
