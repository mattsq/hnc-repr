"""R6: a latent computational reuse world (deliberately favourable to HNC).

Eight independent latent factors ``u`` and eight correlated nuisance factors
``v`` pass through fixed random sinusoids and a random linear map into 128
observed columns, with per-column measurement noise. Every task is a fixed random small tanh network
of a weighted subset of ``u``:

* source tasks (6): weight 1 on u1-u4 and a weak weight on u5-u8; used to
  pretrain the anchor on many labels;
* auxiliary tasks (6): on the aux latent set; the only labels an adaptation
  method may use;
* target tasks (8): on the target latent set, different random functions;
  evaluation only, at 16 to 128 labels.

Knobs: ``nonlinearity`` ('low' | 'medium' | 'high', or a number) sets the
frequency of the random sinusoid mixing layer; ``relatedness`` ('high' | 'low') sets the aux and target latent sets.
The anisotropy knob ``kappa`` is not part of the world: it scales the
preserved source outputs (``output_scales``).

The network is ``latent_factors.TapNet`` (GELU layers with taps, a
``rep``-dimensional embedding and a linear head), trained here with a mean
squared error on standardised regression targets.
"""
import time

import numpy as np
import torch
from torch import nn

from .latent_factors import TapNet

LATENTS = 8
NUISANCE = 8
COLUMNS = 128
# Frequency of the random sinusoid mixing layer. Higher frequency: the factors
# are less linearly decodable from the columns and harder to learn.
MIXING = {'low': 1.0, 'medium': 1.5, 'high': 2.0}
RELATED = {'high': ((4, 5, 6, 7), (4, 5, 6, 7)), 'low': ((6, 7), (4, 5))}  # aux, target sets


def _task_bank(rng, count, weights, hidden=16, gain=2.0):
    """``count`` random tanh networks of latent vectors weighted by ``weights``."""
    bank = []
    for _ in range(count):
        w1 = rng.normal(size=(LATENTS, hidden)) * weights[:, None] * gain / np.sqrt(
            max((weights > 0).sum(), 1))
        b1 = rng.normal(size=hidden) * 0.5
        w2 = rng.normal(size=hidden) / np.sqrt(hidden)
        bank.append((w1, b1, w2))
    return bank


def _apply(bank, u):
    return np.column_stack([np.tanh(u @ w1 + b1) @ w2 for w1, b1, w2 in bank])


def make_world(seed, n=120_000, *, nonlinearity='high', relatedness='high', weak=0.3,
               noise=0.2, n_source=6, n_aux=6, n_target=8):
    """Generate the world. Returns a dict of float32 tensors and float64 arrays.

    ``x`` (n x 128) is standardised with statistics of all rows (rows are
    exchangeable, so this leaks nothing about any split). Task outputs are
    standardised the same way. Also returns the latents for diagnostics.
    """
    freq = MIXING[nonlinearity] if isinstance(nonlinearity, str) else float(nonlinearity)
    aux_set, target_set = RELATED[relatedness]
    rng = np.random.default_rng(60_000 + seed)
    u = rng.normal(size=(n, LATENTS))
    load = rng.normal(size=(NUISANCE, 3))
    v = rng.normal(size=(n, 3)) @ load.T + 0.5 * rng.normal(size=(n, NUISANCE))
    v = v / v.std(0)
    h = np.concatenate([u, v], axis=1)
    # Random sinusoids of factors and nuisances (invertible from many columns, but
    # the factors are not linearly decodable from them), then a random linear map
    # to the observed columns and measurement noise.
    w = rng.normal(size=(h.shape[1], 2 * COLUMNS)) / np.sqrt(h.shape[1])
    h = np.sin(freq * (h @ w) + rng.uniform(0, 2 * np.pi, size=2 * COLUMNS))
    x = h @ (rng.normal(size=(h.shape[1], COLUMNS)) / np.sqrt(h.shape[1]))
    x = x / x.std(0)
    x = x + noise * rng.normal(size=x.shape)
    x = (x - x.mean(0)) / x.std(0)

    src_w = np.full(LATENTS, weak)
    src_w[:4] = 1.0
    aux_w = np.zeros(LATENTS)
    aux_w[list(aux_set)] = 1.0
    tgt_w = np.zeros(LATENTS)
    tgt_w[list(target_set)] = 1.0
    out = {}
    for name, count, weights in (('source', n_source, src_w), ('aux', n_aux, aux_w),
                                 ('target', n_target, tgt_w)):
        y = _apply(_task_bank(rng, count, weights), u)
        out[name] = (y - y.mean(0)) / y.std(0)
    return {'x': torch.tensor(x, dtype=torch.float32), 'u': u, **out,
            'config': {'seed': seed, 'nonlinearity': nonlinearity, 'relatedness': relatedness,
                       'weak': weak, 'noise': noise}}


def splits(n, seed, *, pretrain=100_000, aux=4_000, aux_val=1_000, pool=2_000, test=5_000):
    """Disjoint row indices: pretrain (source labels), aux (adapt), aux_val, pool, test.

    ``pool`` holds the rows from which the few target labels are drawn;
    ``test`` the evaluation rows. Pretraining rows never overlap the others.
    """
    need = pretrain + aux + aux_val + pool + test
    if need > n:
        raise ValueError(f'world has {n} rows, splits need {need}')
    p = np.random.default_rng(70_000 + seed).permutation(n)
    out, start = {}, 0
    for name, k in (('pretrain', pretrain), ('aux', aux), ('aux_val', aux_val), ('pool', pool),
                    ('test', test)):
        out[name] = p[start:start + k]
        start += k
    return out


def output_scales(kappa, k=6):
    """Geometric per-output scales from kappa^-1/2 to kappa^1/2 (all ones for kappa 1)."""
    return torch.tensor(np.geomspace(kappa ** -0.5, kappa ** 0.5, k), dtype=torch.float32)


@torch.enable_grad()
def train_regressor(x, y, *, rep=16, width=256, depth=4, steps=4000, batch=512, lr=1e-3,
                    seed=0, weights=None):
    """Train a TapNet with an MSE head on standardised targets ``y`` (n x k).

    ``weights`` optionally weights the output columns in the loss (used by joint
    multitask pretraining to balance a few aux rows against many source rows;
    rows with a NaN target are ignored). Returns ``(model, info)``.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    model = TapNet(x.shape[1], width, depth, rep, 'supervised', yt.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    wt = torch.ones(yt.shape[1]) if weights is None else torch.as_tensor(weights,
                                                                         dtype=torch.float32)
    start = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(len(x), (min(batch, len(x)),), generator=gen)
        out, _ = model(x[idx])
        tb = yt[idx]
        ok = ~torch.isnan(tb)
        err = torch.where(ok, out - torch.nan_to_num(tb), torch.zeros_like(out)).square()
        loss = (err.sum(0) / ok.sum(0).clamp_min(1) * wt).sum() / wt.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval(), {'train_seconds': time.perf_counter() - start,
                          'final_loss': float(loss.detach())}


@torch.no_grad()
def r2_columns(pred, y):
    """Per-column R^2 of predictions against targets (numpy arrays)."""
    pred, y = np.asarray(pred), np.asarray(y)
    return 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


@torch.no_grad()
def features(model, x, chunk=8192):
    """Return ``(outputs, embedding, taps)`` as numpy, computed in chunks."""
    outs, zs, taps = [], [], None
    for i in range(0, len(x), chunk):
        o, z, t = model(x[i:i + chunk], return_taps=True)
        outs.append(o.numpy())
        zs.append(z.numpy())
        t = [a.numpy() for a in t[:-1]]
        taps = [[a] for a in t] if taps is None else [p + [a] for p, a in zip(taps, t)]
    return np.concatenate(outs), np.concatenate(zs), [np.concatenate(p) for p in taps]


def random_relu_features(x, width=512, seed=0):
    """Fixed random ReLU features of ``x`` (numpy), He-scaled."""
    rng = np.random.default_rng(80_000 + seed)
    w = rng.normal(size=(x.shape[1], width)) * np.sqrt(2.0 / x.shape[1])
    b = rng.normal(size=width) * 0.1
    return np.maximum(np.asarray(x) @ w + b, 0.0)


def ridge_probe_scores(feat_pool, y_pool, feat_test, y_test, budgets, resplits=20, seed=0,
                       alphas=np.logspace(-3, 4, 15)):
    """Mean target R^2 of a ridge probe (alpha by leave-one-out) at each label budget.

    Features are standardised with statistics of ``feat_pool`` and ``feat_test``
    together (inputs only, no labels). Each budget draws ``resplits`` random
    labelled subsets of the pool. Returns ``{budget: (mean R2 over tasks and
    resplits, per-task means)}``.
    """
    from sklearn.linear_model import RidgeCV
    allf = np.concatenate([feat_pool, feat_test])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    fp, ft = (feat_pool - mu) / sd, (feat_test - mu) / sd
    rng = np.random.default_rng(90_000 + seed)
    out = {}
    for b in budgets:
        per = []
        for _ in range(resplits):
            idx = rng.choice(len(fp), size=b, replace=False)
            m = RidgeCV(alphas=alphas * fp.shape[1] / 16).fit(fp[idx], y_pool[idx])
            per.append(r2_columns(m.predict(ft), y_test))
        per = np.mean(per, axis=0)
        out[b] = (float(per.mean()), [float(v) for v in per])
    return out
