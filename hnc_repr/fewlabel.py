"""Few-label adaptation of a frozen SSL anchor (round 4, direction 1).

Tools for comparing few-label readout steering by null-space continuation
(K2's positive result, moved to real tables) with the usual ways of spending
a handful of labels on a pretrained encoder:

* ``loo_ridge_score``: a differentiable leave-one-out ridge R² of label
  targets from a representation, used as the steering objective. With 16 to
  128 labelled rows a two-fold cross-fit (K2's ``readout_score``) trains on 8
  rows per fold; the closed-form leave-one-out score uses every row and is
  exact for ridge, so it is the better few-label objective.
* ``label_targets``: centred one-hot (classification) or standardised
  (regression) target matrices.
* ``finetune``: LP-FT fine-tuning (Kumar et al., 2022) of the whole encoder
  plus a linear head on the labelled rows, optionally with a distillation
  penalty that keeps the anchor's SSL outputs on unlabelled rows (the soft
  counterpart of HNC's hard constraint).
* ``mlp_probe``: a small MLP probe on frozen features with weight decay
  chosen by inner cross-validation on the labelled rows.
* ``class_covering_subset``: nested label subsets that cover every class.
"""
import copy

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from .tabular import functional_model


def label_targets(y, classification):
    """Float target matrix: centred one-hot for classes, standardised column for regression."""
    y = np.asarray(y)
    if classification:
        classes, inv = np.unique(y, return_inverse=True)
        t = np.eye(len(classes))[inv]
    else:
        t = ((y - y.mean()) / (y.std() or 1.0))[:, None]
    return torch.tensor(t - t.mean(0), dtype=torch.float32)


def loo_ridge_score(z, t, ridge=1.0):
    """Leave-one-out ridge R² of targets ``t`` (n x k, centred) from ``z`` (n x d).

    ``z`` is standardised over its own rows; the ridge penalty is ``ridge``
    times the mean diagonal of the kernel, so it is scale-free. Computed in
    the dual (n x n), which is cheap for few labels and exact for ridge with
    an intercept handled by centring. Higher is better; differentiable in
    ``z``.
    """
    n = z.shape[0]
    z = (z - z.mean(0, keepdim=True)) / z.std(0, keepdim=True).clamp_min(1e-6)
    k = z @ z.T
    # Centring the kernel absorbs the intercept; the 1/n term is a small LOO bias we accept.
    lam = ridge * torch.diagonal(k).mean().clamp_min(1e-6)
    h = k @ torch.linalg.inv(k + lam * torch.eye(n, dtype=z.dtype))
    tc = t - t.mean(0, keepdim=True)
    resid = (tc - h @ tc) / (1 - torch.diagonal(h)).clamp_min(1e-3)[:, None]
    return 1 - resid.square().sum() / tc.square().sum().clamp_min(1e-12)


def class_covering_subset(y, budget, rng, classification):
    """Indices of ``budget`` rows from ``y``; for classes, two per class when the budget allows, else one."""
    y = np.asarray(y)
    n = len(y)
    if budget >= n:
        return np.arange(n)
    if not classification:
        return np.sort(rng.choice(n, size=budget, replace=False))
    classes = np.unique(y)
    per = 2 if budget >= 2 * len(classes) else 1
    if budget < len(classes) * per:
        raise ValueError(f'budget {budget} cannot cover {len(classes)} classes')
    chosen = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(per, int((y == c).sum())),
                                        replace=False) for c in classes])
    rest = np.setdiff1d(np.arange(n), chosen)
    extra = rng.choice(rest, size=budget - len(chosen), replace=False)
    return np.sort(np.concatenate([chosen, extra]))


# ------------------------------------------------------------------ fine-tuning

def _fit_head(feats, y, classification, ridge=1.0):
    """Closed-form linear head on standardised features (LP stage of LP-FT)."""
    mu, sd = feats.mean(0, keepdim=True), feats.std(0, keepdim=True).clamp_min(1e-6)
    f = (feats - mu) / sd
    if classification:
        classes = torch.unique(y)
        t = (y[:, None] == classes[None]).float()
    else:
        t = y[:, None].float()
    tm = t.mean(0, keepdim=True)
    d = f.shape[1]
    w = torch.linalg.solve(f.T @ f + ridge * len(f) * torch.eye(d), f.T @ (t - tm))
    if classification:
        w = w * 4.0     # ridge on one-hot gives small logits; scale to a sensible softmax temperature
    return mu, sd, w, tm


class FineTuned(nn.Module):
    """Encoder with a standardising linear head on one tap's columns."""

    def __init__(self, encoder, tap, mu, sd, w, b):
        super().__init__()
        self.encoder, self.tap = encoder, tap
        self.register_buffer('mu', mu)
        self.register_buffer('sd', sd)
        self.head = nn.Linear(w.shape[0], w.shape[1])
        with torch.no_grad():
            self.head.weight.copy_(w.T)
            self.head.bias.copy_(b.flatten())

    def forward(self, x):
        out, taps = self.encoder(x)
        return self.head((taps[:, self.tap] - self.mu) / self.sd), out, taps


@torch.enable_grad()
def finetune(encoder, x, y, classification, *, tap, steps=100, lr=1e-4, weight_decay=1e-2,
             distill_rows=None, distill_weight=0.0, seed=0):
    """LP-FT on labelled rows ``x, y``; returns a ``FineTuned`` copy (encoder not modified).

    The head is first fitted in closed form on the frozen ``tap`` features
    (a slice), then encoder and head are trained full-batch with AdamW for
    ``steps`` steps. With ``distill_weight > 0`` the loss adds that weight
    times the mean squared change of the encoder's SSL outputs on
    ``distill_rows``, divided by their variance under the anchor.
    """
    torch.manual_seed(seed)
    enc = copy.deepcopy(encoder).train()
    y = torch.as_tensor(np.asarray(y))
    with torch.no_grad():
        feats = enc(x)[1][:, tap]
        mu, sd, w, tm = _fit_head(feats, y if classification else (y - y.float().mean()) / y.float().std().clamp_min(1e-6),
                                  classification)
    model = FineTuned(enc, tap, mu, sd, w, tm)
    if classification:
        classes = torch.unique(y)
        target = torch.searchsorted(classes, y)
        loss_fn = lambda out: nn.functional.cross_entropy(out, target)  # noqa: E731
    else:
        ym, ys = y.float().mean(), y.float().std().clamp_min(1e-6)
        target = (y.float() - ym) / ys
        loss_fn = lambda out: nn.functional.mse_loss(out[:, 0], target)  # noqa: E731
        classes = None
    teacher = None
    if distill_weight > 0:
        with torch.no_grad():
            teacher = encoder(distill_rows)[0]
            scale = teacher.var(0).mean().clamp_min(1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        out = model(x)[0]
        loss = loss_fn(out)
        if teacher is not None:
            loss = loss + distill_weight * (model.encoder(distill_rows)[0] - teacher).square().mean() / scale
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    model.classes = classes
    if not classification:
        model.y_mean, model.y_std = float(ym), float(ys)
    return model


@torch.no_grad()
def finetuned_score(model, x, y, classification):
    """Accuracy or R² of the fine-tuned head's own predictions."""
    out = model(x)[0]
    if classification:
        pred = model.classes[out.argmax(1)].numpy()
        return float(accuracy_score(np.asarray(y), pred))
    pred = out[:, 0].numpy() * model.y_std + model.y_mean
    return float(r2_score(np.asarray(y), pred))


# ------------------------------------------------------------------ MLP probe

MLP_ALPHAS = (1e-2, 1.0, 1e2)


def mlp_probe(train, test, y_train, y_test, classification, *, hidden=64, alphas=MLP_ALPHAS,
              folds=3, seed=0, max_iter=500):
    """One-hidden-layer MLP probe on standardised features; L2 ``alpha`` by inner CV."""
    y_train = np.asarray(y_train)
    sc = StandardScaler().fit(train)
    xtr, xte = sc.transform(train), sc.transform(test)
    make = (lambda a: MLPClassifier(hidden_layer_sizes=(hidden,), alpha=a, max_iter=max_iter, random_state=seed)) \
        if classification else (lambda a: MLPRegressor(hidden_layer_sizes=(hidden,), alpha=a, max_iter=max_iter,
                                                       random_state=seed))
    if classification:
        k = min(folds, int(np.bincount(np.unique(y_train, return_inverse=True)[1]).min()))
        splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if k >= 2 else None
    else:
        splitter = KFold(folds, shuffle=True, random_state=seed)
    ym, ys = (0.0, 1.0) if classification else (float(y_train.mean()), float(y_train.std() or 1.0))
    yt = y_train if classification else (y_train - ym) / ys
    if splitter is None:
        best = alphas[len(alphas) // 2]
    else:
        scores = []
        for a in alphas:
            s = []
            for tr, va in splitter.split(xtr, y_train if classification else None):
                m = make(a).fit(xtr[tr], yt[tr])
                s.append(m.score(xtr[va], yt[va]))
            scores.append(np.mean(s))
        best = alphas[int(np.argmax(scores))]
    m = make(best).fit(xtr, yt)
    if classification:
        return float(accuracy_score(y_test, m.predict(xte)))
    return float(r2_score(y_test, m.predict(xte) * ys + ym))


__all__ = ['label_targets', 'loo_ridge_score', 'class_covering_subset', 'finetune', 'FineTuned',
           'finetuned_score', 'mlp_probe', 'functional_model']
