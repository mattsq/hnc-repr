"""Kernel-target alignment of an HNC member's *residual* features (novelty orientation).

Earlier rounds measured how much novelty a member has (affine R2 against the
anchor, residual novelty, CKA). This module measures where the novelty points:
how strongly the part of a member's representation that the anchor does not
predict affinely lines up with a downstream target.

For features F and target matrix Y (a standardised column for regression, a
centred one-hot block for classification) on n held-out rows, with centring
matrix H = I - 11^T/n,

    A(K, Y) = <HKH, H YY^T H>_F / (||HKH||_F ||H YY^T H||_F),

the centred kernel-target alignment (Cortes, Mohri and Rostamizadeh 2012). For
the linear kernel K = F F^T this equals ||Fc^T Yc||_F^2 / (||Fc^T Fc||_F ||Yc^T Yc||_F)
with Fc, Yc column-centred, which costs O(n d k) instead of O(n^2).

The residual features are R = Z_member - (Z_anchor W + b), with the affine map
fitted by (nearly unregularised) least squares on *fit* rows and applied on
disjoint *eval* rows, where the kernel is built. Chance alignment is
controlled by permuting the rows of Y (``permutation_alignment``): we report
the raw alignment, the null mean and standard deviation, the excess
``A - mean(null)``, a z score and the permutation percentile.
"""
import numpy as np

__all__ = ['target_matrix', 'affine_residual', 'centred_alignment', 'rbf_kernel',
           'permutation_alignment', 'residual_alignment', 'whiten']


def target_matrix(y, kind):
    """Standardised (n x 1) column for ``kind='reg'``; centred one-hot for ``'clf'``.

    Binary labels give a single centred column (the two one-hot columns are
    collinear after centring), so ``A`` is the same either way.
    """
    y = np.asarray(y)
    if kind == 'reg':
        y = y.astype(np.float64)
        sd = y.std() or 1.0
        return ((y - y.mean()) / sd)[:, None]
    classes = np.unique(y)
    onehot = (y[:, None] == classes[None, :]).astype(np.float64)
    if len(classes) == 2:
        onehot = onehot[:, 1:]
    return onehot - onehot.mean(0)


def affine_residual(member, anchor, fit, evaluate, ridge=1e-6):
    """Residual of ``member`` after an affine map from ``anchor`` fitted on ``fit`` rows.

    Returns ``(residual on evaluate rows, held-out affine R2)``. ``ridge`` is
    relative to the mean diagonal of the anchor's centred Gram matrix on the fit
    rows; it only guards against rank deficiency.
    """
    a_fit, m_fit = anchor[fit].astype(np.float64), member[fit].astype(np.float64)
    mu_a, mu_m = a_fit.mean(0), m_fit.mean(0)
    ac, mc = a_fit - mu_a, m_fit - mu_m
    gram = ac.T @ ac
    lam = ridge * max(np.trace(gram) / len(gram), 1e-12)
    w = np.linalg.solve(gram + lam * np.eye(len(gram)), ac.T @ mc)
    a_ev, m_ev = anchor[evaluate].astype(np.float64), member[evaluate].astype(np.float64)
    res = m_ev - ((a_ev - mu_a) @ w + mu_m)
    tot = ((m_ev - m_ev.mean(0)) ** 2).sum()
    r2 = float(1 - ((res - res.mean(0)) ** 2).sum() / max(tot, 1e-300))
    return res, r2


def whiten(f, rel_tol=1e-4):
    """Orthonormal basis (n x r) of the centred column space of ``f``.

    Directions with singular value below ``rel_tol`` times the largest are
    dropped. The linear kernel of the result is the projection onto the
    feature subspace, so its alignment with ``y`` measures whether the
    subspace can express ``y`` at all, regardless of how much variance each
    direction carries.
    """
    fc = np.asarray(f, dtype=np.float64)
    fc = fc - fc.mean(0)
    u, sv, _ = np.linalg.svd(fc, full_matrices=False)
    if sv.size == 0 or sv[0] == 0:
        return u[:, :0]
    return u[:, sv > rel_tol * sv[0]]


def _centre_kernel(k):
    return k - k.mean(0, keepdims=True) - k.mean(1, keepdims=True) + k.mean()


def rbf_kernel(f, bandwidth=None):
    """Gaussian kernel with the median-distance bandwidth (on standardised total variance)."""
    f = np.asarray(f, dtype=np.float64)
    f = f - f.mean(0)
    scale = np.sqrt((f ** 2).sum() / len(f)) or 1.0
    f = f / scale
    sq = (f ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * f @ f.T, 0)
    if bandwidth is None:
        iu = np.triu_indices(len(f), 1)
        bandwidth = float(np.sqrt(np.median(d2[iu]) / 2)) or 1.0
    return np.exp(-d2 / (2 * bandwidth ** 2))


def centred_alignment(features=None, y=None, *, kernel=None):
    """Centred alignment of a linear kernel on ``features`` (or a given ``kernel``) with ``y``.

    ``y`` is a target matrix from :func:`target_matrix` (centred again here).
    """
    yc = np.asarray(y, dtype=np.float64)
    yc = yc - yc.mean(0)
    ynorm = np.linalg.norm(yc.T @ yc)
    if kernel is not None:
        kc = _centre_kernel(np.asarray(kernel, dtype=np.float64))
        knorm = np.linalg.norm(kc)
        if knorm == 0 or ynorm == 0:
            return 0.0
        return float(np.sum(yc * (kc @ yc)) / (knorm * ynorm))
    fc = np.asarray(features, dtype=np.float64)
    fc = fc - fc.mean(0)
    knorm = np.linalg.norm(fc.T @ fc)
    if knorm == 0 or ynorm == 0:
        return 0.0
    return float(np.linalg.norm(fc.T @ yc) ** 2 / (knorm * ynorm))


def permutation_alignment(y, *, features=None, kernel=None, permutations=200, rng=None):
    """Alignment plus a permutation null (rows of ``y`` shuffled)."""
    rng = np.random.default_rng(0) if rng is None else rng
    yc = np.asarray(y, dtype=np.float64)
    yc = yc - yc.mean(0)
    ynorm = np.linalg.norm(yc.T @ yc)          # invariant under row permutations
    if kernel is not None:
        kc = _centre_kernel(np.asarray(kernel, dtype=np.float64))
        knorm = np.linalg.norm(kc)
        score = lambda yy: float(np.sum(yy * (kc @ yy)))  # noqa: E731
    else:
        fc = np.asarray(features, dtype=np.float64)
        fc = fc - fc.mean(0)
        knorm = np.linalg.norm(fc.T @ fc)
        score = lambda yy: float(np.linalg.norm(fc.T @ yy) ** 2)  # noqa: E731
    denom = knorm * ynorm
    if denom == 0:
        return dict(alignment=0.0, null_mean=0.0, null_sd=0.0, excess=0.0, z=0.0, percentile=0.5)
    a = score(yc) / denom
    null = np.array([score(yc[rng.permutation(len(yc))]) / denom for _ in range(permutations)])
    sd = float(null.std())
    return dict(alignment=float(a), null_mean=float(null.mean()), null_sd=sd,
                excess=float(a - null.mean()), z=float((a - null.mean()) / sd) if sd > 0 else 0.0,
                percentile=float((null < a).mean() + 0.5 * (null == a).mean()))


def _cross_fit_residual_target(y, anchor, fit, evaluate, ridge=1e-3):
    """Target with the part a ridge readout of the anchor predicts removed (fitted on fit rows)."""
    a_fit = anchor[fit].astype(np.float64)
    mu = a_fit.mean(0)
    ac = a_fit - mu
    gram = ac.T @ ac
    lam = ridge * max(np.trace(gram) / len(gram), 1e-12)
    yf = y[fit]
    w = np.linalg.solve(gram + lam * np.eye(len(gram)), ac.T @ (yf - yf.mean(0)))
    return y[evaluate] - ((anchor[evaluate].astype(np.float64) - mu) @ w + yf.mean(0))


def residual_alignment(member, anchor, y, *, splits=3, permutations=200, seed=0, rbf=True,
                       eval_cap=1000):
    """Alignment summary of ``member``'s anchor-residual features with target matrix ``y``.

    Rows are split at random into halves ``splits`` times; the affine map (and
    the anchor readout used for ``*_perp``) is fitted on one half and the
    kernels are built on the other (at most ``eval_cap`` rows). Values are
    averaged over splits. Keys: ``resid_*`` (residual features, linear
    kernel), ``resid_white_*`` (projection kernel of the whitened residual,
    see :func:`whiten`), ``resid_rbf_*`` (residual features, Gaussian kernel), ``resid_perp_*``
    (residual features against the anchor-residualised target), ``member_*`` and
    ``anchor_*`` (the full representations, linear kernel), and
    ``heldout_affine_r2``.
    """
    rng = np.random.default_rng(seed)
    n = len(anchor)
    acc = {}

    def add(prefix, d):
        for k, v in d.items():
            acc.setdefault(f'{prefix}_{k}', []).append(v)

    for _ in range(splits):
        p = rng.permutation(n)
        fit, ev = p[: n // 2], p[n // 2:][:eval_cap]
        res, r2 = affine_residual(member, anchor, fit, ev)
        acc.setdefault('heldout_affine_r2', []).append(r2)
        yev = y[ev]
        add('resid', permutation_alignment(yev, features=res, permutations=permutations, rng=rng))
        yperp = _cross_fit_residual_target(y, anchor, fit, ev)
        add('resid_perp', permutation_alignment(yperp, features=res, permutations=permutations,
                                                rng=rng))
        add('member', permutation_alignment(yev, features=member[ev], permutations=permutations,
                                            rng=rng))
        add('anchor', permutation_alignment(yev, features=anchor[ev], permutations=permutations,
                                            rng=rng))
        add('resid_white', permutation_alignment(yev, features=whiten(res),
                                                 permutations=permutations, rng=rng))
        if rbf:
            add('resid_rbf', permutation_alignment(yev, kernel=rbf_kernel(res),
                                                   permutations=permutations, rng=rng))
    return {k: float(np.mean(v)) for k, v in acc.items()}
