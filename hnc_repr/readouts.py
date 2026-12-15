"""K5: anchor-centred readouts for a bank of representations.

The protocol v2 probe (``evaluation.tuned_probe``) concatenates every block,
standardises it, and tunes one L2 penalty for the whole bank. If the members
are near copies of the anchor, that single penalty treats the anchor and the
small member-minus-anchor differences alike. The readouts here treat the anchor
as a prior instead:

* ``novel_components``: each member's anchor-residualised part. The member is
  standardised with statistics from unlabelled rows, a ridge map from the
  (standardised) anchor is fitted on unlabelled rows only, and the residual of
  that map is taken on the rows to be probed. The residual keeps its natural
  size (the fraction of member variance the anchor cannot explain).
* ``weighted_probe``: a linear probe on blocks with a separate weight per
  block. A weight ``w`` on a block is the same as dividing that block's L2
  penalty by ``w**2``, so tuning the weights jointly with the global penalty
  is the two-penalty (or three-penalty) ridge or logistic readout. Weights and
  the penalty are chosen together by K-fold log loss (classification) or
  leave-one-out error (regression) on the labelled rows only. A weight of 0
  drops the block, and ties go to the smallest extra weights, so the readout
  falls back to the anchor-only probe when the extra blocks do not help the
  inner validation.
* ``combined_linear_kernel``: ``K0 + alpha * K_novel``. For linear kernels this
  is exactly the weighted probe with weight ``sqrt(alpha)`` on the novel block
  (tested), so it is not run separately.
* ``pca_compress``: unsupervised compression of a bank to a given width (PCA
  fitted on unlabelled rows), the distillation baseline.

Scaling conventions match protocol v2. A ``'standard'`` block is standardised
per feature on the labelled rows and divided by ``sqrt(width)``, so one anchor
block alone is exactly the ``tuned_probe`` / ``tuned_ridge`` transform. A
``'centre'`` block (for novel components) is only centred and divided by
``sqrt(width)``, so a near-zero residual stays near zero instead of being
inflated to unit variance.
"""
import itertools
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import log_loss, r2_score
from sklearn.model_selection import StratifiedKFold
from .evaluation import classification_metrics
from .probes import V2_CS

RIDGE_ALPHAS = tuple(np.logspace(-3, 3, 7))     # experiments.strong_anchor.ALPHAS
NOVEL_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
RAW_WEIGHTS = (0.5, 1.0, 2.0)
MODES = ('standard', 'centre')


# ------------------------------------------------------------------ novel components

def _standardiser(x):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    return mu, np.where(sd > 1e-8, sd, 1.0)


def novel_components(anchor_unlabelled, members_unlabelled, anchor_rows, members_rows, *,
                     ridge=1e-3):
    """Anchor-residualised member blocks on ``rows``, fitted on unlabelled rows only.

    ``members_*`` are lists of arrays (one per member). Every member is
    standardised with its unlabelled-row statistics; the anchor likewise. A
    ridge map (penalty ``ridge`` times the number of unlabelled rows) from the
    standardised anchor plus intercept to each standardised member is fitted on
    the unlabelled rows and applied to ``rows``.

    Returns ``(novel, info)``: ``novel`` is the concatenation of the residuals
    on ``rows`` (in member-SD units), ``info`` has per member the fraction of
    member variance on ``rows`` left in the residual (``1 - affine R²``, out of
    sample with respect to the map).
    """
    a_mu, a_sd = _standardiser(np.asarray(anchor_unlabelled, dtype=float))
    au = (np.asarray(anchor_unlabelled, dtype=float) - a_mu) / a_sd
    ar = (np.asarray(anchor_rows, dtype=float) - a_mu) / a_sd
    n, d = au.shape
    design = np.concatenate([au, np.ones((n, 1))], axis=1)
    penalty = ridge * n * np.eye(d + 1)
    penalty[-1, -1] = 0.0
    gram = design.T @ design + penalty
    design_rows = np.concatenate([ar, np.ones((len(ar), 1))], axis=1)
    blocks, fractions = [], []
    for mu_, mr in zip(members_unlabelled, members_rows, strict=True):
        m_mu, m_sd = _standardiser(np.asarray(mu_, dtype=float))
        mu_s = (np.asarray(mu_, dtype=float) - m_mu) / m_sd
        mr_s = (np.asarray(mr, dtype=float) - m_mu) / m_sd
        coef = np.linalg.solve(gram, design.T @ mu_s)
        resid = mr_s - design_rows @ coef
        blocks.append(resid)
        total = float(((mr_s - mr_s.mean(axis=0)) ** 2).sum())
        left = float(((resid - resid.mean(axis=0)) ** 2).sum())
        fractions.append(left / total if total > 0 else 0.0)
    return np.concatenate(blocks, axis=1), {'novel_variance_fraction': fractions}


def combined_linear_kernel(anchor, novel, alpha):
    """``K0 + alpha * K_novel`` for linear kernels on already-transformed blocks."""
    return anchor @ anchor.T + alpha * (novel @ novel.T)


def pca_compress(blocks_unlabelled, blocks_rows, dimension, seed=0):
    """Standardise the concatenated bank on unlabelled rows, PCA there, project ``rows``."""
    xu = np.concatenate([np.asarray(b, dtype=float) for b in blocks_unlabelled], axis=1)
    xr = np.concatenate([np.asarray(b, dtype=float) for b in blocks_rows], axis=1)
    mu, sd = _standardiser(xu)
    k = min(dimension, xu.shape[0] - 1, xu.shape[1])
    pca = PCA(n_components=k, random_state=seed).fit((xu - mu) / sd)
    return pca.transform((xr - mu) / sd)


# ------------------------------------------------------------------ weighted probe

class WeightedTransform:
    """Per-block scaling (fitted on labelled training rows) with per-block weights."""

    def __init__(self, modes):
        if any(m not in MODES for m in modes):
            raise ValueError(f'modes must be in {MODES}')
        self.modes = tuple(modes)

    def fit(self, blocks):
        self.stats = []
        for b, mode in zip(blocks, self.modes, strict=True):
            b = np.asarray(b, dtype=float)
            mu = b.mean(axis=0)
            sd = _standardiser(b)[1] if mode == 'standard' else np.ones(b.shape[1])
            self.stats.append((mu, sd * np.sqrt(b.shape[1])))
        return self

    def parts(self, blocks):
        return [(np.asarray(b, dtype=float) - mu) / s for b, (mu, s) in zip(blocks, self.stats,
                                                                            strict=True)]


def _assemble(parts, weights):
    return np.concatenate([p * w for p, w in zip(parts, weights, strict=True) if w > 0], axis=1)


def weight_grid(grids):
    """All weight tuples, ordered so smaller extra weights come first (tie preference)."""
    combos = list(itertools.product(*grids))
    return sorted(combos, key=lambda w: (sum(w[1:]), w))


def _fit_logistic(x, y, c, seed, model=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        warnings.filterwarnings('ignore', message=".*'C' was deprecated", category=FutureWarning)
        if model is None:
            model = LogisticRegression(C=c, max_iter=2000, random_state=seed, warm_start=True)
        else:
            model.set_params(C=c)
        return model.fit(x, y)


def _select_classification(parts_fn, y, combos, cs, folds, seed):
    y = np.asarray(y)
    counts = np.bincount(np.unique(y, return_inverse=True)[1])
    k = min(folds, int(counts.min()))
    if k < 2:
        return combos[0], float(cs[len(cs) // 2]), None
    classes = np.unique(y)
    losses = np.zeros((len(combos), len(cs)))
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y):
        ptr, pva = parts_fn(tr, va)
        for i, w in enumerate(combos):
            xtr, xva = _assemble(ptr, w), _assemble(pva, w)
            model = None
            for j, c in enumerate(cs):                  # warm start along the C path
                model = _fit_logistic(xtr, y[tr], c, seed, model)
                losses[i, j] += log_loss(y[va], model.predict_proba(xva), labels=classes)
    flat = np.round(losses, 10)
    i, j = np.unravel_index(int(np.argmin(flat)), flat.shape)   # first minimum: smallest weights, C
    return combos[i], float(cs[j]), losses


def weighted_probe(train_blocks, test_blocks, y_train, y_test, *, modes, grids, task,
                   cs=V2_CS, alphas=RIDGE_ALPHAS, folds=5, seed=0, clip=True):
    """Linear probe with jointly tuned per-block weights and a global penalty.

    ``grids[i]`` is the weight grid for block ``i``; block 0 is the reference
    and normally has grid ``(1.0,)``. Classification: logistic regression, (weights, C)
    by stratified K-fold log loss (fold count capped by the smallest class;
    with fewer than two rows in a class the smallest weights and the middle C
    are used, as ``evaluation.select_c`` does). Regression: ridge on the
    standardised target, (weights, alpha) by leave-one-out squared error; with
    ``clip`` the test features are clipped to their training range, as in
    ``strong_anchor.tuned_ridge(clip=True)``.

    Returns the test metric(s), the chosen weights and the penalty.
    """
    y_train = np.asarray(y_train)
    combos = weight_grid(grids)
    if task == 'classification':
        def parts_fn(tr, va):
            tf = WeightedTransform(modes).fit([b[tr] for b in train_blocks])
            return tf.parts([b[tr] for b in train_blocks]), tf.parts([b[va] for b in train_blocks])
        w, c, _ = _select_classification(parts_fn, y_train, combos, cs, folds, seed)
        tf = WeightedTransform(modes).fit(train_blocks)
        xtr = _assemble(tf.parts(train_blocks), w)
        xte = _assemble(tf.parts(test_blocks), w)
        model = _fit_logistic(xtr, y_train, c, seed)
        out = classification_metrics(y_test, model.predict_proba(xte), model.classes_)
        out.update(c=c, weights=list(w))
        return out
    tf = WeightedTransform(modes).fit(train_blocks)
    ptr, pte = tf.parts(train_blocks), tf.parts(test_blocks)
    mu, sd = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
    ys = (y_train - mu) / sd
    best = None
    for w in combos:
        xtr = _assemble(ptr, w)
        model = RidgeCV(alphas=alphas, store_cv_results=True).fit(xtr, ys)
        errs = model.cv_results_.mean(axis=0)
        j = int(np.argmin(np.round(errs, 12)))
        if best is None or round(errs[j], 12) < round(best[0], 12):
            best = (errs[j], w, float(alphas[j]))
    _, w, alpha = best
    xtr, xte = _assemble(ptr, w), _assemble(pte, w)
    if clip:
        xte = np.clip(xte, xtr.min(axis=0), xtr.max(axis=0))
    model = Ridge(alpha=alpha).fit(xtr, ys)
    pred = model.predict(xte) * sd + mu
    return {'r2': float(r2_score(y_test, pred)), 'alpha': alpha, 'weights': list(w)}


def two_penalty(train_anchor, train_novel, test_anchor, test_novel, y_train, y_test, *, task,
                weights=NOVEL_WEIGHTS, **kw):
    """[anchor, novel] with a separately tuned novel-block weight (anchor as the prior)."""
    return weighted_probe([train_anchor, train_novel], [test_anchor, test_novel], y_train, y_test,
                          modes=('standard', 'centre'), grids=((1.0,), tuple(weights)), task=task,
                          **kw)


def three_block(train_raw, train_anchor, train_novel, test_raw, test_anchor, test_novel,
                y_train, y_test, *, task, raw_weights=RAW_WEIGHTS, weights=NOVEL_WEIGHTS, **kw):
    """[anchor, raw, novel] with separately tuned raw and novel weights (anchor weight 1)."""
    return weighted_probe([train_anchor, train_raw, train_novel], [test_anchor, test_raw, test_novel],
                          y_train, y_test, modes=('standard', 'standard', 'centre'),
                          grids=((1.0,), tuple(raw_weights), tuple(weights)), task=task, **kw)
