"""R7 T5: label-free pseudo-tasks for the task-covariance probe prior.

T1 (``task_prior``) builds a prior over probe weights from ridge readouts of
labelled auxiliary tasks. Here the auxiliary tasks are replaced by targets
that need no labels at all, only unlabelled inputs and the frozen anchor:

* ``source_outputs``: the anchor's own source-task outputs (its head);
* ``input_columns``: observed input columns (denoising readouts);
* ``input_pcs``: principal components of the inputs;
* ``masked_column_readouts``: masked-column prediction, the readout of column
  ``j`` fitted on the anchor's layers computed with column ``j`` masked;
* ``random_functions``: random small tanh networks of a few random directions
  of a feature matrix (inputs, layers or the embedding), mimicking the
  "function of a few factors" shape of real tasks without knowing the factors;
* ``cluster_indicators``: k-means cluster one-hots;
* ``spectral_view``: no pseudo-task; the prior covariance is a power of the
  feature covariance, ``Sigma = C^p`` (``p = 0`` is ridge, large ``p`` approaches PCA).

Every generator returns a matrix of pseudo-targets (rows x tasks) defined on all
rows, or, for readouts, the readout predictions directly. Pseudo-targets are
then passed to ``task_prior.aux_readouts`` exactly like labelled auxiliary
tasks, so the prior is ``(1 - alpha) K_layers + alpha P P^T`` as in T1.
"""
import numpy as np
import torch

from . import task_prior as tp
from .reuse_world import features


def _centre_scale(y, rows):
    ref = y if rows is None else y[rows]
    return (y - ref.mean(0)) / (ref.std(0) + 1e-9)


def source_outputs(o, rows=None):
    """The anchor's own outputs, standardised on ``rows``."""
    return _centre_scale(np.asarray(o, dtype=np.float64), rows)


def input_columns(x, count, seed, rows=None):
    """``count`` randomly chosen input columns (all if ``count`` >= columns)."""
    x = np.asarray(x, dtype=np.float64)
    cols = np.random.default_rng([730_000, seed, count]).permutation(x.shape[1])[:count]
    return _centre_scale(x[:, np.sort(cols)], rows)


def input_pcs(x, count, rows=None):
    """Top ``count`` principal component scores of the inputs (unit variance)."""
    return _centre_scale(tp.principal_components(np.asarray(x, dtype=np.float64), rows,
                                                 k=count), rows)


def random_functions(f, count, seed, rows=None, directions=4, hidden=16, gain=2.0, tag=0):
    """``count`` random tanh networks, each of ``directions`` random unit directions of ``f``.

    ``f`` is standardised first, so each direction has roughly unit variance and
    the networks have the same form as the world's tasks (``reuse_world._task_bank``)
    but act on directions of the observed features instead of the latents.
    """
    fs = tp.standardise(np.asarray(f, dtype=np.float64), rows)
    rng = np.random.default_rng([740_000, seed, count, tag])
    out = []
    for _ in range(count):
        d = rng.normal(size=(fs.shape[1], directions))
        d /= np.linalg.norm(d, axis=0)
        s = fs @ d
        s /= (s if rows is None else s[rows]).std(0) + 1e-9
        w1 = rng.normal(size=(directions, hidden)) * gain / np.sqrt(directions)
        b1 = rng.normal(size=hidden) * 0.5
        w2 = rng.normal(size=hidden) / np.sqrt(hidden)
        out.append(np.tanh(s @ w1 + b1) @ w2)
    return _centre_scale(np.column_stack(out), rows)


def cluster_indicators(f, k, seed, rows=None):
    """Centred one-hot k-means cluster indicators of standardised ``f`` (fit on ``rows``)."""
    from sklearn.cluster import KMeans
    fs = tp.standardise(np.asarray(f, dtype=np.float64), rows)
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(fs if rows is None else fs[rows])
    lab = km.predict(fs)
    onehot = np.eye(k)[lab]
    return _centre_scale(onehot, rows)


def anchor_layers(model, x):
    """Concatenated frozen layers (taps + embedding) of ``model`` on ``x`` (numpy)."""
    _, z, taps = features(model, x)
    return np.concatenate(taps + [z], 1)


def masked_column_readouts(model, x, cols, rows, h=None, mask_value=0.0):
    """Masked-column prediction readouts.

    For each column ``j`` in ``cols``: compute the anchor's layers on ``x`` with
    column ``j`` set to ``mask_value`` (the column mean, as ``x`` is
    standardised), fit a ridge readout of ``x_j`` from those masked layers on
    ``rows``, and apply the same affine readout to the unmasked layers ``h``.
    The pseudo-task's prior direction is therefore "what in the representation
    predicts a column when that column is hidden". Returns ``(predictions on all
    rows (n x len(cols)), LOO R2 per column on ``rows``)``.
    """
    from sklearn.linear_model import RidgeCV
    xt = torch.as_tensor(x, dtype=torch.float32)
    if h is None:
        h = anchor_layers(model, xt)
    preds, r2s = [], []
    alphas = np.logspace(-3, 4, 15) * h.shape[1] / 16
    for j in cols:
        xm = xt[rows].clone()
        xm[:, j] = mask_value
        hm = anchor_layers(model, xm)
        mu, sd = hm.mean(0), hm.std(0) + 1e-6
        y = x[rows, j].astype(np.float64)
        m = RidgeCV(alphas=alphas, store_cv_results=True).fit((hm - mu) / sd, y)
        preds.append(m.predict((h - mu) / sd))
        r2s.append(1 - m.cv_results_.mean(0).min() / y.var())
    return np.column_stack(preds), np.array(r2s)


def spectral_view(h, power, rows=None, k=512):
    """Features whose linear kernel is ``Z C^power Z^T`` (Z standardised, C its covariance).

    In principal coordinates the scores already have variance equal to the
    eigenvalues; scaling them by ``eig^(power / 2)`` multiplies the prior
    variance of each principal direction by ``eig^power``.
    """
    pcs = tp.principal_components(np.asarray(h, dtype=np.float64), rows, k=k)
    ref = pcs if rows is None else pcs[rows]
    eig = ref.var(0)
    eig = eig / eig.max()
    return pcs * np.clip(eig, 1e-12, None) ** (power / 2)


def residualise(p, z, rows=None):
    """Remove from ``p`` its least-squares fit on ``z`` (plus intercept), fitted on ``rows``.

    Used to make pseudo-task predictions orthogonal (on ``rows``) to the anchor's
    embedding, i.e. to what the anchor already makes its source outputs from:
    a label-free bet that a new task needs directions the source tasks did not.
    """
    za = np.column_stack([np.ones(len(z)), np.asarray(z, dtype=np.float64)])
    ref_z, ref_p = (za, p) if rows is None else (za[rows], p[rows])
    beta, *_ = np.linalg.lstsq(ref_z, ref_p, rcond=None)
    return p - za @ beta
