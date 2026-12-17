"""R7 T1: a learned task-covariance prior for frozen few-shot probes.

Ordinary ridge regression puts an isotropic Gaussian prior on the probe
weights, ``w ~ N(0, s^2 I)``, in its chosen feature coordinates. Here the
prior covariance is learned from auxiliary tasks:

    Sigma_alpha = (1 - alpha) I + alpha Sigma_aux,
    Sigma_aux   = (1 / T) sum_t b_t b_t^T,

with ``b_t`` the ridge readout of auxiliary task ``t``, both in whitened (or
standardised) feature coordinates, each term scaled to unit average prior
variance per row. The probe is the generalised ridge estimate

    w = argmin ||y - Z w||^2 + lam w^T Sigma_alpha^{-1} w,

which is kernel ridge regression with ``K = Z Sigma_alpha Z^T``. Since
``Z Sigma_aux Z^T = (1/T) P P^T`` with ``P`` the auxiliary readouts' predictions,
the learned part of the kernel does not depend on the coordinates, and

    K_alpha = (1 - alpha) K_base + alpha K_aux

with ``K_base`` the base (isotropic) kernel and ``K_aux`` the inner product of
the auxiliary predictions. Equivalently: ridge on the concatenation
``[sqrt(1 - alpha) Z, sqrt(alpha) P]`` after scaling each block to unit mean
squared row norm. A view is a feature matrix with that normalisation.

Selection: ``alpha`` (or any other candidate kernel, such as the number of
principal components) and ``lam`` are chosen from the labelled rows only, by
exact leave-one-out error per target task (closed form for kernel ridge with an
effectively unpenalised intercept), by leave-one-out error averaged over the
target tasks, or by marginal likelihood. Target test rows never select anything.
"""
import numpy as np

ALPHAS = (0.0, 0.25, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0)
LAMBDAS = np.logspace(-4, 3, 15)  # relative to the mean diagonal of the kernel
INTERCEPT = 1e3  # prior variance of the intercept, relative to the mean kernel diagonal


def standardise(h, rows=None):
    """Standardise columns with statistics of ``rows`` (unlabelled rows only)."""
    ref = h if rows is None else h[rows]
    return (h - ref.mean(0)) / (ref.std(0) + 1e-6)


def as_view(f, rows=None):
    """Centre a feature matrix and scale it to unit mean squared row norm on ``rows``."""
    ref = f if rows is None else f[rows]
    f = f - ref.mean(0)
    ref = f if rows is None else f[rows]
    return (f / np.sqrt((ref ** 2).sum(1).mean() + 1e-12)).astype(np.float64)


def whiten(h, rows=None, rel_floor=1e-3):
    """Whitened principal coordinates of ``h`` (eigenvalues below ``rel_floor`` times the largest dropped)."""
    hs = standardise(h, rows)
    ref = hs if rows is None else hs[rows]
    cov = ref.T @ ref / len(ref)
    e, v = np.linalg.eigh(cov)
    e, v = e[::-1], v[:, ::-1]
    keep = e > rel_floor * e[0]
    return hs @ v[:, keep] / np.sqrt(e[keep])


def principal_components(h, rows=None, k=256):
    """Top-``k`` principal component scores of standardised ``h`` (unscaled), largest first."""
    hs = standardise(h, rows)
    ref = hs if rows is None else hs[rows]
    _, _, vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    return hs @ vt[:k].T


def aux_readouts(h, y_aux, aux_rows, rows=None, alphas=np.logspace(-3, 4, 15)):
    """Ridge readouts of each auxiliary task from standardised ``h``, fit on ``aux_rows``.

    ``y_aux`` holds the labels of the aux rows only (len(aux_rows) x tasks).

    The penalty is chosen per task by leave-one-out on the aux rows. Returns
    ``(predictions on all rows, per-task coefficient vectors, per-task LOO R2)``.
    """
    from sklearn.linear_model import RidgeCV
    hs = standardise(h, rows)
    y = np.asarray(y_aux, dtype=np.float64)
    m = RidgeCV(alphas=alphas * hs.shape[1] / 16, alpha_per_target=True, store_cv_results=True)
    m.fit(hs[aux_rows], y)
    pred = m.predict(hs)
    if pred.ndim == 1:
        pred = pred[:, None]
    loo = m.cv_results_.reshape(len(aux_rows), y.shape[1], -1).mean(0).min(-1)
    r2 = 1 - loo / y.var(0)
    return pred, m.coef_, r2


def gram(view, lab, test):
    """``(K_lab, K_test_lab)`` blocks of the linear kernel of a view."""
    fl = view[lab]
    return fl @ fl.T, view[test] @ fl.T


def loo_errors(k, y, lambdas=LAMBDAS, intercept=INTERCEPT):
    """Exact leave-one-out squared errors of kernel ridge, per penalty and task.

    ``k`` (n x n), ``y`` (n x tasks). An intercept with prior variance
    ``intercept`` times the mean diagonal is added to the kernel. Penalties
    are relative to the mean diagonal. Returns ``(len(lambdas), tasks)``.
    """
    scale = np.trace(k) / len(k)
    ki = k + intercept * scale
    e, u = np.linalg.eigh(ki)
    e = np.clip(e, 0, None)
    uy = u.T @ y
    out = np.empty((len(lambdas), y.shape[1]))
    for i, lam in enumerate(lambdas):
        g = e / (e + lam * scale)
        fit = u @ (g[:, None] * uy)
        hdiag = (u ** 2) @ g
        res = (y - fit) / np.clip(1 - hdiag, 1e-9, None)[:, None]
        out[i] = (res ** 2).mean(0)
    return out


def kernel_predict(k, k_test, y, lam, intercept=INTERCEPT):
    """Kernel ridge predictions on test rows for one relative penalty (all tasks)."""
    scale = np.trace(k) / len(k)
    ki = k + intercept * scale
    coef = np.linalg.solve(ki + lam * scale * np.eye(len(k)), y)
    return (k_test + intercept * scale) @ coef


def neg_log_evidence(k, y, lambdas=LAMBDAS, intercept=INTERCEPT):
    """Negative log marginal likelihood of each task under ``y ~ N(0, s^2 (K + lam I))``.

    The overall scale ``s^2`` is profiled out; the intercept is part of ``K`` as in
    ``loo_errors``. Returns ``(len(lambdas), tasks)`` (constants dropped).
    """
    scale = np.trace(k) / len(k)
    e, u = np.linalg.eigh(k + intercept * scale)
    e = np.clip(e, 0, None)
    uy2 = (u.T @ y) ** 2
    n = len(k)
    out = np.empty((len(lambdas), y.shape[1]))
    for i, lam in enumerate(lambdas):
        d = e + lam * scale
        out[i] = 0.5 * n * np.log((uy2 / d[:, None]).sum(0) / n) + 0.5 * np.log(d).sum()
    return out


MODES = ('task', 'joint', 'evidence')


def select_predict(cands, y, lambdas=LAMBDAS, modes=('task',)):
    """Choose a (candidate kernel, penalty) and predict, under each selection mode.

    Modes: ``task`` = least LOO error per target task; ``joint`` = least LOO
    error averaged over the target tasks (one choice shared by all tasks, as
    sklearn's ``RidgeCV`` does for multi-output targets); ``evidence`` = largest
    marginal likelihood per task (empirical Bayes). ``cands``: list of
    ``(K_lab, K_test_lab)``; ``K_test_lab`` may be a callable that builds it (only
    selected candidates are built). With one mode returns ``(predictions (test x
    tasks), chosen candidate per task, chosen penalty per task)``; with several, a
    dict mode -> that triple.
    """
    tasks = y.shape[1]
    crit = {}
    if 'task' in modes or 'joint' in modes:
        errs = np.stack([loo_errors(k, y, lambdas) for k, _ in cands])  # cand x lam x task
        crit['task'] = errs
        crit['joint'] = np.repeat(errs.mean(-1, keepdims=True), tasks, axis=-1)
    if 'evidence' in modes:
        crit['evidence'] = np.stack([neg_log_evidence(k, y, lambdas) for k, _ in cands])
    built, out = {}, {}
    for mode in modes:
        c_all = crit[mode]
        flat = c_all.reshape(-1, tasks).argmin(0)
        ci, li = np.unravel_index(flat, c_all.shape[:2])
        pred = None
        for c, l in sorted(set(zip(ci.tolist(), li.tolist()))):
            cols = [t for t in range(tasks) if ci[t] == c and li[t] == l]
            if c not in built:
                kt = cands[c][1]
                built[c] = kt() if callable(kt) else kt
            if pred is None:
                pred = np.empty((built[c].shape[0], tasks))
            pred[:, cols] = kernel_predict(cands[c][0], built[c], y[:, cols], lambdas[l])
        out[mode] = (pred, ci, np.asarray(lambdas)[li])
    return out[modes[0]] if len(modes) == 1 else out


def mixture(base, aux, alpha):
    """Kernel blocks of ``(1 - alpha) base + alpha aux`` (each a ``gram`` pair)."""
    return ((1 - alpha) * base[0] + alpha * aux[0], (1 - alpha) * base[1] + alpha * aux[1])


def r2_columns(pred, y):
    return 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def generalised_ridge(z, y, sigma, lam):
    """Reference primal solution ``argmin ||y - z w||^2 + lam w^T sigma^{-1} w`` (no intercept)."""
    return sigma @ z.T @ np.linalg.solve(z @ sigma @ z.T + lam * np.eye(len(z)), y)
