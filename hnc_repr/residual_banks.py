"""T3: complementary feature banks built by residual prediction.

A bank is a list of small adapters over the frozen anchor's concatenated layer
activations ``h``. The bank's features are the adapters' outputs, concatenated.

* **Residual bank** (boosting in representation space across tasks): member 1
  is trained to predict the auxiliary tasks ``Y``. Every later member is trained
  to predict the *out-of-fold residuals* of a ridge readout of ``Y`` from the
  bank so far. Each member has a narrow bottleneck (``rep`` dims, fewer than the
  number of tasks) feeding one linear head for all residual columns, so it can
  only fit residual structure that is shared across tasks.
* **Independent bank**: the same members, each trained on ``Y`` with another seed.
* **Wide adapter**: one adapter with the bank's total width, trained on ``Y``.

Every adapter is trained with AdamW and keeps the checkpoint with the lowest
loss on the validation rows (aux validation labels, never target labels).
"""
import time

import numpy as np
import torch
from torch import nn

from .adaptation import Adapter
from .reuse_world import RELATED, LATENTS, _apply, _task_bank

ALPHAS = np.logspace(-3, 4, 15)


def extra_aux_tasks(seed, u, count, relatedness='high'):
    """``count`` further auxiliary tasks on the aux latent set, from a separate stream.

    The R6 world's own tasks are unchanged (their random stream is untouched).
    Outputs are standardised over the rows given.
    """
    aux_set = RELATED[relatedness][0]
    weights = np.zeros(LATENTS)
    weights[list(aux_set)] = 1.0
    rng = np.random.default_rng(61_000 + seed)
    y = _apply(_task_bank(rng, count, weights), np.asarray(u))
    return (y - y.mean(0)) / y.std(0)


def _standardise(z_fit, *others):
    mu, sd = z_fit.mean(0), z_fit.std(0) + 1e-6
    return [(z - mu) / sd for z in (z_fit, *others)]


def ridge_fit_predict(z_fit, y_fit, z_new, alphas=ALPHAS):
    """Ridge (alpha by leave-one-out, shared over columns) fitted on ``z_fit``; predicts ``z_new``."""
    from sklearn.linear_model import RidgeCV
    zf, zn = _standardise(z_fit, z_new)
    m = RidgeCV(alphas=alphas * zf.shape[1] / 16).fit(zf, y_fit)
    return m.predict(zn)


def oof_residuals(z, y, folds=5, seed=0):
    """Out-of-fold residuals ``y - yhat`` of a ridge readout of ``y`` from ``z``."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(z))
    pred = np.empty_like(y)
    for part in np.array_split(order, folds):
        keep = np.setdiff1d(order, part)
        pred[part] = ridge_fit_predict(z[keep], y[keep], z[part])
    return y - pred


def r2(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    return float((1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())


@torch.enable_grad()
def fit_adapter(h_tr, y_tr, h_val, y_val, rep, *, hidden=0, steps=3000, lr=1e-3, batch=256,
                seed=0, weight_decay=1e-4, eval_every=100, mu=None, sd=None):
    """Train an ``Adapter`` (``h`` -> ``rep`` -> linear head on ``y``) with validation checkpointing.

    ``mu``/``sd`` standardise ``h`` (defaults: statistics of ``h_tr``) and are
    stored on the adapter so that ``embed`` applies them. Returns ``(adapter, info)``.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    h = torch.as_tensor(np.asarray(h_tr), dtype=torch.float32)
    hv = torch.as_tensor(np.asarray(h_val), dtype=torch.float32)
    mu = h.mean(0) if mu is None else mu
    sd = h.std(0) + 1e-6 if sd is None else sd
    h, hv = (h - mu) / sd, (hv - mu) / sd
    y = torch.as_tensor(np.asarray(y_tr), dtype=torch.float32)
    yv = torch.as_tensor(np.asarray(y_val), dtype=torch.float32)
    ad = Adapter(h.shape[1], rep, y.shape[1], hidden)
    opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, best_step = np.inf, None, 0
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(len(h), (min(batch, len(h)),), generator=gen)
        loss = (ad(h[idx])[0] - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                val = float((ad(hv)[0] - yv).square().mean())
            if val < best:
                best, best_step = val, step
                best_state = {k: v.clone() for k, v in ad.state_dict().items()}
    ad.load_state_dict(best_state)
    ad.mu, ad.sd = mu, sd
    return ad.eval(), {'seconds': time.perf_counter() - start, 'val_loss': best,
                       'best_step': best_step}


@torch.no_grad()
def embed(adapter, h):
    h = (torch.as_tensor(np.asarray(h), dtype=torch.float32) - adapter.mu) / adapter.sd
    return adapter(h)[1].numpy().astype(np.float64)


def bank_features(members, h):
    return np.concatenate([embed(m, h) for m in members], 1)


def _stage_record(members, h_tr, y_tr, h_val, y_val, target_var, info):
    z_tr, z_val = bank_features(members, h_tr), bank_features(members, h_val)
    return {'members': len(members), 'dims': z_tr.shape[1],
            'aux_train_r2': r2(ridge_fit_predict(z_tr, y_tr, z_tr), y_tr),
            'aux_val_r2': r2(ridge_fit_predict(z_tr, y_tr, z_val), y_val),
            'fit_target_var': target_var, **info}


def residual_bank(h_tr, y_tr, h_val, y_val, members, rep, *, hidden=0, seed=0, folds=5,
                  init=None, **fit):
    """Sequential residual bank. Returns ``(adapters, stages)``.

    Member ``k > 1`` fits the out-of-fold ridge residuals of ``y`` from the bank's
    first ``k - 1`` members on the training rows. Its validation target is the
    residual of the same readout (fitted on the training rows) on the
    validation rows. ``stages[k-1]`` records the bank after ``k`` members.

    ``init`` optionally gives fixed starting features ``(z_tr, z_val)`` (for
    example the anchor embedding); the first member then already fits their
    residuals, and bank features always exclude them.
    """
    h_tr, h_val = np.asarray(h_tr), np.asarray(h_val)
    y_tr, y_val = np.asarray(y_tr, dtype=np.float64), np.asarray(y_val, dtype=np.float64)
    mu = torch.as_tensor(h_tr, dtype=torch.float32).mean(0)
    sd = torch.as_tensor(h_tr, dtype=torch.float32).std(0) + 1e-6
    bank, stages = [], []
    r_tr, r_val = y_tr, y_val
    for k in range(members):
        if bank or init is not None:
            z_tr = np.concatenate(([init[0]] if init is not None else [])
                                  + ([bank_features(bank, h_tr)] if bank else []), 1)
            z_val = np.concatenate(([init[1]] if init is not None else [])
                                   + ([bank_features(bank, h_val)] if bank else []), 1)
            r_tr = oof_residuals(z_tr, y_tr, folds=folds, seed=seed + k)
            r_val = y_val - ridge_fit_predict(z_tr, y_tr, z_val)
        m, info = fit_adapter(h_tr, r_tr, h_val, r_val, rep, hidden=hidden,
                              seed=seed + 1000 * k, mu=mu, sd=sd, **fit)
        bank.append(m)
        stages.append(_stage_record(bank, h_tr, y_tr, h_val, y_val, float(r_tr.var(0).mean()),
                                    info))
    return bank, stages


def independent_bank(h_tr, y_tr, h_val, y_val, members, rep, *, hidden=0, seed=0, **fit):
    """``members`` adapters, each fitted on ``y`` with a different seed. Returns ``(adapters, stages)``."""
    h_tr, h_val = np.asarray(h_tr), np.asarray(h_val)
    mu = torch.as_tensor(h_tr, dtype=torch.float32).mean(0)
    sd = torch.as_tensor(h_tr, dtype=torch.float32).std(0) + 1e-6
    bank, stages = [], []
    for k in range(members):
        m, info = fit_adapter(h_tr, y_tr, h_val, y_val, rep, hidden=hidden, seed=seed + 1000 * k,
                              mu=mu, sd=sd, **fit)
        bank.append(m)
        stages.append(_stage_record(bank, h_tr, y_tr, h_val, y_val,
                                    float(np.asarray(y_tr).var(0).mean()), info))
    return bank, stages


def crossfit_residual_bank(h_tr, y_tr, h_val, y_val, members, rep, *, hidden=0, seed=0, folds=2,
                           **fit):
    """Residual bank whose residual targets are out-of-fold for the *members* too.

    ``residual_bank`` cross-fits only the ridge readout; its members have already
    seen every training row, so in-sample residuals understate the bank's real
    error. Here each member is also trained once per fold on the other folds'
    rows. The residual target of a row in fold ``j`` is ``y`` minus a ridge
    readout (fitted on rows outside ``j``) of the fold-``j`` copies' features, which
    is how the full bank is used on new data. The returned bank holds the
    members trained on all training rows. Costs ``folds + 1`` adapters per member.
    """
    h_tr, h_val = np.asarray(h_tr), np.asarray(h_val)
    y_tr, y_val = np.asarray(y_tr, dtype=np.float64), np.asarray(y_val, dtype=np.float64)
    mu = torch.as_tensor(h_tr, dtype=torch.float32).mean(0)
    sd = torch.as_tensor(h_tr, dtype=torch.float32).std(0) + 1e-6
    parts = np.array_split(np.random.default_rng(seed).permutation(len(h_tr)), folds)
    bank, copies, stages = [], [[] for _ in parts], []
    r_tr, r_val = y_tr, y_val
    for k in range(members):
        if bank:
            r_tr = np.empty_like(y_tr)
            for j, part in enumerate(parts):
                keep = np.setdiff1d(np.arange(len(h_tr)), part)
                zj = bank_features(copies[j], h_tr)
                r_tr[part] = y_tr[part] - ridge_fit_predict(zj[keep], y_tr[keep], zj[part])
            z_tr, z_val = bank_features(bank, h_tr), bank_features(bank, h_val)
            r_val = y_val - ridge_fit_predict(z_tr, y_tr, z_val)
        m, info = fit_adapter(h_tr, r_tr, h_val, r_val, rep, hidden=hidden,
                              seed=seed + 1000 * k, mu=mu, sd=sd, **fit)
        bank.append(m)
        if k + 1 < members:
            for j, part in enumerate(parts):
                keep = np.setdiff1d(np.arange(len(h_tr)), part)
                c, _ = fit_adapter(h_tr[keep], r_tr[keep], h_val, r_val, rep, hidden=hidden,
                                   seed=seed + 1000 * k + 17 * (j + 1), mu=mu, sd=sd, **fit)
                copies[j].append(c)
        stages.append(_stage_record(bank, h_tr, y_tr, h_val, y_val, float(r_tr.var(0).mean()),
                                    info))
    return bank, stages

