"""Round 4, direction 2: label-free steering objectives for HNC walks.

Every objective here is a differentiable score of a member's representation
``z`` on the steering rows (higher is better) that uses no task labels. They
are screened in K2's latent-factor world (``hnc_repr.latent_factors``), where
the anchor's final representation is known to discard factors that its first
layer and the raw columns still carry, so the right answer is known.

Families (spec strings for :func:`make_objective`):

* ``'residual'``: K2's in-sample residual novelty against the anchor and earlier
  members (the round 1 to 3b baseline).
* ``'xnov'``: cross-fitted linear novelty, ``1 - R^2`` of predicting ``z`` from
  the existing representations on held-out folds (residual without in-sample
  inflation).
* ``'knov'``: cross-fitted *nonlinear* novelty: as ``xnov``, but the predictors
  also include random Fourier features of the existing representations, so
  information that is only a nonlinear function of the anchor does not count.
* ``'recon_raw'``: cross-fitted ridge R^2 of reconstructing the standardised
  raw columns from ``z``.
* ``'recon_resid'``: as ``recon_raw``, but the targets are the raw columns
  residualised on the existing representations, i.e. the part of the input
  that the anchor (and earlier members) discard.
* ``'recon_tap0'``: reconstruct the anchor's own first hidden layer (top
  principal components), residualised on the existing representations.
* ``'infomax'``: Gaussian total-correlation proxy (log-determinant of the
  correlation matrix of ``z``, with earlier members fixed) minus an
  invariance penalty between clean and corrupted inputs, so new directions
  must carry signal rather than input noise.
* ``'ica'``: non-Gaussianity (log-cosh negentropy) of the whitened
  representation, an independence-style objective.
* ``'oracle'``: labelled reference, not label-free: readout of s2, s3 and s4
  jointly (as K2's readout steering, for a ceiling).
"""
import math

import torch

from .latent_factors import readout_score
from .objectives import residual_novelty

LABEL_FREE = ('residual', 'xnov', 'knov', 'recon_raw', 'recon_resid', 'recon_tap0', 'infomax',
              'ica')
NEGENTROPY_GAUSS = 0.3745672075  # E log cosh(nu) for nu ~ N(0, 1)


def _centre(a):
    return a - a.mean(0, keepdim=True)


def _standardise(a):
    return _centre(a) / a.std(0, keepdim=True).clamp_min(1e-6)


def residualise(t, e, ridge=1e-3):
    """Part of ``t`` (n x p) not linearly predictable from ``e`` (n x q), centred.

    Ridge relative to the mean feature energy of ``e``. Fixed (no gradient).
    """
    t, e = _centre(t.detach()), _standardise(e.detach())
    lam = ridge * e.square().sum() / e.shape[1]
    w = torch.linalg.solve(e.T @ e + lam * torch.eye(e.shape[1], dtype=e.dtype), e.T @ t)
    return t - e @ w


def random_fourier(e, features=256, seed=0):
    """Random Fourier features (RBF, length scale sqrt(width)) of standardised ``e``."""
    e = _standardise(e.detach())
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(e.shape[1], features, generator=gen, dtype=e.dtype) / math.sqrt(e.shape[1])
    b = torch.rand(features, generator=gen, dtype=e.dtype) * 2 * math.pi
    return math.sqrt(2.0 / features) * torch.cos(e @ w + b)


def principal_components(a, k):
    """Top ``k`` principal component scores of ``a`` (fixed)."""
    a = _centre(a.detach())
    u, s, _ = torch.linalg.svd(a, full_matrices=False)
    return u[:, :k] * s[:k]


def xfit_novelty(z, predictors, ridge=1e-1):
    """Cross-fitted novelty: 1 - two-fold ridge R^2 of ``z`` from ``predictors`` (fixed)."""
    return 1 - readout_score(predictors, _centre(z), ridge=ridge)


def correlation_logdet(z, fixed=None, eps=1e-2):
    """Mean log-determinant of the correlation matrix of ``[fixed, z]`` minus that of ``fixed``.

    A Gaussian proxy for minus the total correlation of the new block given the
    fixed one: higher when ``z``'s dimensions are less redundant with each other
    and with ``fixed``.
    """
    s = _standardise(z)
    if fixed is not None:
        f = _standardise(fixed.detach())
        s = torch.cat([f, s], dim=1)
    c = s.T @ s / (s.shape[0] - 1)
    eye = torch.eye(c.shape[0], dtype=c.dtype)
    value = torch.linalg.slogdet(c + eps * eye)[1]
    if fixed is not None:
        cf = f.T @ f / (f.shape[0] - 1)
        value = value - torch.linalg.slogdet(cf + eps * torch.eye(cf.shape[0], dtype=c.dtype))[1]
    return value / z.shape[1]


def invariance_penalty(z, z_aug):
    """Mean squared difference of clean and corrupted representations, in clean-std units."""
    mu, sd = z.mean(0, keepdim=True), z.std(0, keepdim=True).clamp_min(1e-6)
    return ((z - mu) / sd - (z_aug - mu) / sd).square().mean()


def negentropy(z, eps=1e-3):
    """Mean log-cosh negentropy of the whitened ``z`` (FastICA contrast).

    Whitening uses a Cholesky factor of the (lightly regularised) covariance;
    an eigendecomposition has unstable gradients when eigenvalues nearly tie.
    """
    zc = _centre(z)
    c = zc.T @ zc / (zc.shape[0] - 1)
    c = c + eps * c.diagonal().mean() * torch.eye(c.shape[0], dtype=c.dtype)
    chol = torch.linalg.cholesky(c)
    u = torch.linalg.solve_triangular(chol, zc.T, upper=False).T
    g = torch.log(torch.cosh(u.clamp(-20, 20))).mean(0)
    return (g - NEGENTROPY_GAUSS).square().mean() * 100


def make_objective(spec, run, ctx, *, invariance=1.0):
    """Steering objective (a function of flat theta) for a spec in ``LABEL_FREE`` or ``'oracle'``.

    ``ctx`` holds fixed tensors on the steering rows: ``x`` (inputs), ``x_aug``
    (one fixed corruption of them), ``existing`` (anchor representation and
    earlier members, concatenated), ``anchor_tap0`` (the anchor's first hidden
    layer), and, for ``'oracle'`` only, ``oracle_targets``. Returns ``None``
    for ``'random'``.
    """
    if spec in (None, 'random'):
        return None
    x, existing = ctx['x'], ctx['existing']
    rep = lambda th: run(th, x)[1]
    if spec == 'residual':
        return lambda th: residual_novelty(rep(th), existing)
    if spec == 'xnov':
        return lambda th: xfit_novelty(rep(th), existing)
    if spec == 'knov':
        preds = torch.cat([existing, random_fourier(existing, seed=ctx.get('seed', 0))], dim=1)
        return lambda th: xfit_novelty(rep(th), preds)
    if spec == 'recon_raw':
        t = _standardise(x)
        return lambda th: readout_score(rep(th), t)
    if spec == 'recon_resid':
        t = residualise(_standardise(x), existing)
        return lambda th: readout_score(rep(th), t)
    if spec == 'recon_tap0':
        t = residualise(principal_components(ctx['anchor_tap0'], 32), existing)
        return lambda th: readout_score(rep(th), t)
    if spec == 'infomax':
        fixed = existing[:, ctx['anchor_width']:] if existing.shape[1] > ctx['anchor_width'] else None
        x_aug = ctx['x_aug']

        def objective(th):
            z = rep(th)
            return correlation_logdet(z, fixed) - invariance * invariance_penalty(z, run(th, x_aug)[1])
        return objective
    if spec == 'ica':
        return lambda th: negentropy(rep(th))
    if spec == 'oracle':
        t = ctx['oracle_targets']
        return lambda th: readout_score(rep(th), t)
    raise ValueError(f'unknown objective spec {spec!r}')
