"""Nonlinear probes with nested hyperparameter selection (round 4).

Three probe families, each tuned only on the labelled training rows:

* ``kernel_probe``: RBF kernel ridge on the protocol v2 total-variance-scaled
  concatenation of blocks. Bandwidth is a multiplier of the median squared
  distance on the training rows, so the probe is exactly invariant to block
  duplication (duplicating every column leaves scaled distances unchanged).
  Classification regresses centred one-hot targets and predicts the arg max
  (least-squares kernel classification).
* ``anchor_kernel_probe``: the kernel analogue of K5's anchor-centred
  readout. Block 0 is the anchor; the kernel is
  ``(K_anchor + w * mean_m K_member_m) / (1 + w)`` with a tuned ``w`` that may
  be 0 (anchor alone). Each block gets its own median-heuristic bandwidth.
* ``mlp_probe``: one hidden layer (ReLU), L2 penalty and number of full-batch
  Adam epochs chosen jointly by inner cross-validation. All inner-fold and
  penalty combinations train together as one batched model.

Hyperparameters are chosen by inner K-fold mean squared error on the
(centred one-hot or standardised) targets, which is smoother than accuracy at
64 labels. Every function returns ``{'score': accuracy or R², 'params': ...}``.
"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

from .probes import FeatureTransform

GAMMAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)                 # multipliers of 1 / median squared distance
ALPHAS = tuple(np.logspace(-4, 1, 6))         # kernel ridge penalties (kernel diagonal is 1)
MEMBER_WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
MLP_HIDDEN = 64
MLP_PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
MLP_EPOCHS = (10, 25, 50, 100, 200, 400)
MLP_LR = 3e-3


# ------------------------------------------------------------------ shared helpers

def _targets(y_train, classification):
    """Centred regression targets and a decoder from predictions to labels or values."""
    y_train = np.asarray(y_train)
    if classification:
        classes = np.unique(y_train)
        onehot = (y_train[:, None] == classes[None]).astype(np.float64)
        mu = onehot.mean(0)
        return onehot - mu, lambda f: classes[np.argmax(f + mu, axis=1)]
    mu, sd = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
    return ((y_train - mu) / sd)[:, None], lambda f: f[:, 0] * sd + mu


def _score(y_test, pred, classification):
    return float(accuracy_score(y_test, pred) if classification else r2_score(y_test, pred))


def _folds(y, classification, seed):
    n = len(y)
    k = 5 if n >= 200 else 3
    if classification:
        counts = np.unique(y, return_counts=True)[1]
        k = max(2, min(k, int(counts.min())))
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(n), y))
    return list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(n)))


def _sqdist(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.maximum(d, 0.0)


def _median(d2):
    off = d2[~np.eye(len(d2), dtype=bool)] if d2.shape[0] == d2.shape[1] else d2.ravel()
    off = off[off > 0]
    return float(np.median(off)) if len(off) else 1.0


def _ridge_path(k_train, k_val, y, alphas):
    """Kernel ridge predictions on validation rows for every alpha (one eigendecomposition)."""
    s, u = np.linalg.eigh(k_train)
    s = np.clip(s, 0.0, None)
    uty = u.T @ y
    kvu = k_val @ u
    return [kvu @ (uty / (s + a)[:, None]) for a in alphas]


def _select(kernels, y, folds, alphas):
    """Pick (kernel index, alpha) by inner-fold MSE. ``kernels`` are full train x train matrices."""
    err = np.zeros((len(kernels), len(alphas)))
    for i, k in enumerate(kernels):
        for tr, va in folds:
            preds = _ridge_path(k[np.ix_(tr, tr)], k[np.ix_(va, tr)], y[tr], alphas)
            err[i] += [((p - y[va]) ** 2).sum() for p in preds]
    i, j = np.unravel_index(np.argmin(err), err.shape)
    return int(i), int(j)


def _fit_predict(k_train, k_test, y, alpha):
    return k_test @ np.linalg.solve(k_train + alpha * np.eye(len(k_train)), y)


# ------------------------------------------------------------------ kernel probes

def kernel_probe(train_blocks, test_blocks, y_train, y_test, *, classification, seed=0,
                 gammas=GAMMAS, alphas=ALPHAS):
    """RBF kernel ridge on the total-variance-scaled concatenation of ``train_blocks``."""
    tf = FeatureTransform('total').fit(train_blocks)
    xtr = tf.transform(train_blocks).astype(np.float64)
    xte = tf.transform(test_blocks).astype(np.float64)
    y, decode = _targets(y_train, classification)
    d_tr, d_te = _sqdist(xtr, xtr), _sqdist(xte, xtr)
    med = _median(d_tr)
    kernels = [np.exp(-g / med * d_tr) for g in gammas]
    i, j = _select(kernels, y, _folds(np.asarray(y_train), classification, seed), alphas)
    pred = decode(_fit_predict(kernels[i], np.exp(-gammas[i] / med * d_te), y, alphas[j]))
    return {'score': _score(y_test, pred, classification),
            'params': {'gamma': gammas[i], 'alpha': float(alphas[j])}}


def _block_distances(train_blocks, test_blocks):
    out = []
    for a, b in zip(train_blocks, test_blocks, strict=True):
        tf = FeatureTransform('total').fit([a])
        xa, xb = tf.transform([a]).astype(np.float64), tf.transform([b]).astype(np.float64)
        d_tr = _sqdist(xa, xa)
        out.append((d_tr, _sqdist(xb, xa), _median(d_tr)))
    return out


def anchor_kernel_probe(train_blocks, test_blocks, y_train, y_test, *, classification, seed=0,
                        gammas=GAMMAS, alphas=ALPHAS, weights=MEMBER_WEIGHTS):
    """Anchor-centred additive RBF kernel: block 0 is the anchor, the rest are members.

    ``K = (K_0 + w * mean(K_1..K_m)) / (1 + w)`` with ``w`` in ``weights`` (0
    gives the anchor's kernel alone) and one bandwidth multiplier shared by
    all blocks, each relative to its own median squared distance.
    """
    if len(train_blocks) < 2:
        raise ValueError('anchor_kernel_probe needs the anchor and at least one member block')
    dist = _block_distances(train_blocks, test_blocks)
    y, decode = _targets(y_train, classification)
    combos, kernels = [], []
    for g in gammas:
        ks = [np.exp(-g / med * d) for d, _, med in dist]
        k0, km = ks[0], np.mean(ks[1:], axis=0)
        for w in weights:
            combos.append((g, w))
            kernels.append((k0 + w * km) / (1 + w))
    i, j = _select(kernels, y, _folds(np.asarray(y_train), classification, seed), alphas)
    g, w = combos[i]
    kt = [np.exp(-g / med * d) for _, d, med in dist]
    k_test = (kt[0] + w * np.mean(kt[1:], axis=0)) / (1 + w)
    pred = decode(_fit_predict(kernels[i], k_test, y, alphas[j]))
    return {'score': _score(y_test, pred, classification),
            'params': {'gamma': g, 'member_weight': w, 'alpha': float(alphas[j])}}


# ------------------------------------------------------------------ MLP probe

def _mlp_inputs(train_blocks, test_blocks):
    """Per-feature standardisation, total input variance matched to one 256-column block,
    test rows clipped to the training range."""
    tf = FeatureTransform('total').fit(train_blocks)
    xtr, xte = tf.transform(train_blocks), tf.transform(test_blocks)
    xte = np.clip(xte, xtr.min(0), xtr.max(0))
    scale = np.sqrt(256.0)
    return (torch.as_tensor(xtr * scale, dtype=torch.float32),
            torch.as_tensor(xte * scale, dtype=torch.float32))


def _train_batched(x, y, masks, penalties, epochs, classification, seed, hidden=MLP_HIDDEN, lr=MLP_LR,
                   x_eval=None):
    """Train ``len(masks)`` one-hidden-layer MLPs at once (full batch, Adam).

    ``masks`` is (B, n) row weights, ``penalties`` (B,) L2 coefficients.
    Returns predictions on ``x_eval`` (or ``x``) of shape (B, n_eval, out) at
    every epoch count in ``epochs``.
    """
    g = torch.Generator().manual_seed(seed)
    b, (n, d), out = len(masks), x.shape, y.shape[1]
    w1 = (torch.randn(b, d, hidden, generator=g) / np.sqrt(d)).requires_grad_()
    b1 = torch.zeros(b, 1, hidden, requires_grad=True)
    w2 = (torch.randn(b, hidden, out, generator=g) / np.sqrt(hidden)).requires_grad_()
    b2 = torch.zeros(b, 1, out, requires_grad=True)
    opt = torch.optim.Adam([w1, b1, w2, b2], lr=lr)
    masks = torch.as_tensor(masks, dtype=torch.float32)
    pen = torch.as_tensor(penalties, dtype=torch.float32)
    xe = x if x_eval is None else x_eval
    xb = x.expand(b, n, d)
    snaps = {}
    target = y.argmax(1) if classification else y

    def forward(inp):
        return torch.relu(inp @ w1 + b1) @ w2 + b2

    for e in range(1, max(epochs) + 1):
        f = forward(xb)
        if classification:
            loss_rows = torch.nn.functional.cross_entropy(f.reshape(-1, out), target.repeat(b),
                                                          reduction='none').reshape(b, n)
        else:
            loss_rows = ((f - y) ** 2).sum(-1)
        loss = ((loss_rows * masks).sum(1) / masks.sum(1)).sum()
        loss = loss + (pen * (w1.square().sum((1, 2)) + w2.square().sum((1, 2)))).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if e in epochs:
            with torch.no_grad():
                snaps[e] = forward(xe.expand(b, *xe.shape))
    return snaps


def mlp_probe(train_blocks, test_blocks, y_train, y_test, *, classification, seed=0,
              penalties=MLP_PENALTIES, epochs=MLP_EPOCHS):
    """One-hidden-layer MLP; L2 penalty and epoch count chosen by inner K-fold loss."""
    xtr, xte = _mlp_inputs(train_blocks, test_blocks)
    y_np = np.asarray(y_train)
    if classification:
        classes = np.unique(y_np)
        y = torch.as_tensor((y_np[:, None] == classes[None]).astype(np.float32))
    else:
        mu, sd = float(np.mean(y_np)), float(np.std(y_np)) or 1.0
        y = torch.as_tensor(((y_np - mu) / sd)[:, None], dtype=torch.float32)
    folds = _folds(y_np, classification, seed)
    combos = [(p, f) for p in penalties for f in range(len(folds))]
    masks = np.zeros((len(combos), len(y_np)))
    for i, (_, f) in enumerate(combos):
        masks[i, folds[f][0]] = 1.0
    snaps = _train_batched(xtr, y, masks, [p for p, _ in combos], epochs, classification, seed)
    err = np.zeros((len(penalties), len(epochs)))
    for ei, e in enumerate(epochs):
        f = snaps[e]
        for i, (p, k) in enumerate(combos):
            va = torch.as_tensor(folds[k][1])
            if classification:
                loss = torch.nn.functional.cross_entropy(f[i, va], y[va].argmax(1), reduction='sum')
            else:
                loss = ((f[i, va] - y[va]) ** 2).sum()
            err[penalties.index(p), ei] += float(loss)
    pi, ei = np.unravel_index(np.argmin(err), err.shape)
    best_p, best_e = penalties[pi], epochs[ei]
    final = _train_batched(xtr, y, np.ones((1, len(y_np))), [best_p], (best_e,), classification,
                           seed + 1, x_eval=xte)[best_e][0].numpy()
    if classification:
        pred = classes[final.argmax(1)]
    else:
        pred = final[:, 0] * sd + mu
    return {'score': _score(y_test, pred, classification),
            'params': {'penalty': float(best_p), 'epochs': int(best_e)}}
