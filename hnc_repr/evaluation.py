"""Low-label frozen-probe evaluation with nested regularisation tuning.

Everything fitted for a probe (scaling, optional PCA, the regularisation choice
and the final logistic model) sees only the labelled training rows of that
draw. Test rows are touched only to compute the reported metrics.
"""
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DEFAULT_CS = tuple(np.logspace(-3, 3, 7))


def sample_label_budget(y, budget, rng, min_per_class=2):
    """Return indices of `budget` labelled rows drawn from `y`, covering every class.

    Each class first receives `min_per_class` rows (fewer only if the class has
    fewer rows), then the rest are drawn uniformly without replacement from
    the remaining rows. `budget=None` or a budget at least `len(y)` returns all
    rows.
    """
    y = np.asarray(y)
    n = len(y)
    if budget is None or budget >= n:
        return np.arange(n)
    classes = np.unique(y)
    if budget < len(classes) * min_per_class:
        raise ValueError(f'budget {budget} cannot cover {len(classes)} classes '
                         f'with {min_per_class} rows each')
    chosen = []
    for c in classes:
        idx = np.flatnonzero(y == c)
        chosen.extend(rng.choice(idx, size=min(min_per_class, len(idx)), replace=False))
    chosen = np.array(chosen, dtype=int)
    rest = np.setdiff1d(np.arange(n), chosen)
    extra = rng.choice(rest, size=budget - len(chosen), replace=False)
    return np.sort(np.concatenate([chosen, extra]))


class BlockTransform:
    """Per-block standardisation (each block scaled by 1/sqrt(width)) and optional PCA.

    Matches `hnc_repr.probes.probe`, so blocks of different widths contribute
    equal total variance before concatenation.
    """

    def __init__(self, dimension=None, seed=0):
        self.dimension, self.seed = dimension, seed

    def fit(self, blocks):
        self.scalers = [StandardScaler().fit(b) for b in blocks]
        x = self._scale(blocks)
        self.pca = None
        if self.dimension is not None and self.dimension < x.shape[1]:
            k = min(self.dimension, x.shape[0] - 1, x.shape[1])
            self.pca = PCA(n_components=k, random_state=self.seed).fit(x)
        return self

    def _scale(self, blocks):
        return np.concatenate([s.transform(b) / np.sqrt(b.shape[1])
                               for s, b in zip(self.scalers, blocks, strict=True)], axis=1)

    def transform(self, blocks):
        x = self._scale(blocks)
        return self.pca.transform(x) if self.pca is not None else x


def _fit_logistic(x, y, c, seed):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        # scikit-learn >= 1.10 deprecates C in favour of alpha; C keeps 1.3+ support.
        warnings.filterwarnings('ignore', message=".*'C' was deprecated", category=FutureWarning)
        return LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(x, y)


def select_c(blocks, y, *, cs=DEFAULT_CS, dimension=None, folds=5, seed=0):
    """Choose C by stratified K-fold log loss on the labelled rows only.

    The transform (scaling and PCA) is refitted inside each fold. The number of
    folds is capped by the smallest class count; with fewer than two rows in
    some class, the middle of the grid is returned.
    """
    y = np.asarray(y)
    k = min(folds, int(np.bincount(np.unique(y, return_inverse=True)[1]).min()))
    if k < 2:
        return float(cs[len(cs) // 2])
    classes = np.unique(y)
    losses = np.zeros(len(cs))
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y):
        tf = BlockTransform(dimension, seed).fit([b[tr] for b in blocks])
        xtr, xva = tf.transform([b[tr] for b in blocks]), tf.transform([b[va] for b in blocks])
        for j, c in enumerate(cs):
            model = _fit_logistic(xtr, y[tr], c, seed)
            losses[j] += log_loss(y[va], model.predict_proba(xva), labels=classes)
    # Ties go to the stronger regulariser (smaller C).
    return float(cs[int(np.argmin(np.round(losses, 10)))])


def classification_metrics(y_true, proba, classes):
    y_true = np.asarray(y_true)
    pred = classes[np.argmax(proba, axis=1)]
    out = {'accuracy': float(accuracy_score(y_true, pred)),
           'log_loss': float(log_loss(y_true, proba, labels=classes))}
    present = np.unique(y_true)
    if len(present) < 2:
        out['auroc'] = float('nan')
    elif len(classes) == 2:
        out['auroc'] = float(roc_auc_score(y_true, proba[:, 1]))
    else:
        out['auroc'] = float(roc_auc_score(y_true, proba, labels=classes, multi_class='ovr'))
    return out


def tuned_probe(train_blocks, test_blocks, y_train, y_test, *, cs=DEFAULT_CS,
                dimension=None, folds=5, seed=0):
    """Nested-tuned logistic probe; returns accuracy, AUROC, log loss and chosen C."""
    y_train = np.asarray(y_train)
    c = select_c(train_blocks, y_train, cs=cs, dimension=dimension, folds=folds, seed=seed)
    tf = BlockTransform(dimension, seed).fit(train_blocks)
    model = _fit_logistic(tf.transform(train_blocks), y_train, c, seed)
    proba = model.predict_proba(tf.transform(test_blocks))
    out = classification_metrics(y_test, proba, model.classes_)
    out['c'] = c
    out['dimension'] = int(tf.pca.n_components_ if tf.pca is not None
                           else sum(b.shape[1] for b in train_blocks))
    return out
