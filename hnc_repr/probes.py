"""Train-only feature scaling and regularised linear probes.

Protocol v2 (F2, December 2026). The default probe is now duplication-invariant:

* ``scaling='total'``: each feature is standardised on the training rows, then
  the whole representation is divided by ``sqrt(total dimension)`` so it has
  unit total variance whatever its width. For an L2-penalised linear model,
  ``k`` exact copies of a block then reach exactly the same optimum as one copy
  (the penalty-minimising split puts ``w / sqrt(k)`` on each copy), so
  concatenating a block with itself cannot change the probe.
* ``c='tuned'``: the inverse regularisation strength is chosen by stratified
  K-fold log loss on the labelled training rows only
  (``hnc_repr.evaluation.select_c``).

The round 1 probe (each block standardised and scaled by ``1/sqrt(block
width)``, fixed ``C = 1``) rewards repeated blocks, because ``k`` copies cut the
effective L2 penalty by ``k``. It stays reachable with
``probe(..., scaling='block', c=1.0)``.
"""
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

SCALINGS = ('block', 'global', 'total')
DEFAULT_SCALING = 'total'
DEFAULT_C = 'tuned'
# Wider than E1's 1e-3..1e3 grid: total scaling shrinks features by sqrt(width), and
# E1's tuned C already reached the top of its grid on synthetic at full labels.
V2_CS = tuple(np.logspace(-2, 5, 8))
LEGACY = dict(scaling='block', c=1.0)


class FeatureTransform:
    """Standardise blocks on training rows, rescale, then optionally apply PCA.

    ``scaling``:
      * ``'block'``: each block divided by ``sqrt(block width)`` (round 1 default),
        so every block has unit total variance.
      * ``'global'``: plain per-feature standardisation of the concatenation.
      * ``'total'``: per-feature standardisation, then the whole representation
        divided by ``sqrt(total width)`` (unit total variance; duplication-invariant
        for L2-penalised linear models).
    """

    def __init__(self, scaling=DEFAULT_SCALING, dimension=None, seed=0):
        if scaling not in SCALINGS:
            raise ValueError(f'scaling must be one of {SCALINGS}, got {scaling!r}')
        self.scaling, self.dimension, self.seed = scaling, dimension, seed

    def fit(self, blocks):
        blocks = [np.asarray(b) for b in blocks]
        self.scalers = [StandardScaler().fit(b) for b in blocks]
        self.total = sum(b.shape[1] for b in blocks)
        x = self._scale(blocks)
        self.pca = None
        if self.dimension is not None and self.dimension < x.shape[1]:
            k = min(self.dimension, x.shape[0] - 1, x.shape[1])
            self.pca = PCA(n_components=k, random_state=self.seed).fit(x)
        return self

    def _scale(self, blocks):
        parts = []
        for s, b in zip(self.scalers, blocks, strict=True):
            z = s.transform(np.asarray(b))
            if self.scaling == 'block':
                z = z / np.sqrt(z.shape[1])
            parts.append(z)
        x = np.concatenate(parts, axis=1)
        if self.scaling == 'total':
            x = x / np.sqrt(self.total)
        return x

    def transform(self, blocks):
        x = self._scale(blocks)
        return self.pca.transform(x) if self.pca is not None else x


def fit_logistic(x, y, c, seed):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        # scikit-learn >= 1.10 deprecates C in favour of alpha; C keeps 1.3+ support.
        warnings.filterwarnings('ignore', message=".*'C' was deprecated", category=FutureWarning)
        return LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(x, y)


def probe(train_blocks, test_blocks, y_train, y_test, *, c=DEFAULT_C, scaling=None,
          dimension=None, seed=0, cs=None, folds=5):
    """Logistic probe on concatenated blocks; returns test accuracy.

    The protocol v2 default, ``probe(...)``, is total-variance scaling with nested-tuned
    C over ``V2_CS``: invariant to exact block duplication.

    ``c`` is a number (fixed inverse regularisation) or ``'tuned'`` (nested
    K-fold choice over ``cs`` on the training rows only). ``scaling`` is one of
    ``SCALINGS``. If ``scaling`` is not given it is ``'total'``, except that a
    numeric ``c`` without ``scaling`` keeps round 1 ``'block'`` scaling (with a
    FutureWarning), so the round 1 drivers, which pass ``c=1.0``, still reproduce
    their committed numbers. The round 1 probe is ``probe(..., scaling='block', c=1.0)``.
    """
    y_train = np.asarray(y_train)
    if scaling is None:
        if isinstance(c, str):
            scaling = DEFAULT_SCALING
        else:
            scaling = 'block'
            warnings.warn("probe(c=<number>) without scaling keeps the round 1 block scaling, which "
                          "rewards duplicated blocks; pass scaling='total' (or c='tuned') for protocol v2",
                          FutureWarning, stacklevel=2)
    if isinstance(c, str):
        if c != 'tuned':
            raise ValueError(f"c must be a number or 'tuned', got {c!r}")
        from .evaluation import select_c
        c = select_c(train_blocks, y_train, cs=V2_CS if cs is None else cs,
                     dimension=dimension, folds=folds, seed=seed, scaling=scaling)
    tf = FeatureTransform(scaling, dimension, seed).fit(train_blocks)
    model = fit_logistic(tf.transform(train_blocks), y_train, float(c), seed)
    return float(accuracy_score(y_test, model.predict(tf.transform(test_blocks))))
