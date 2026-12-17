import numpy as np

from hnc_repr import task_prior as tp


def _data(seed=0, n=40, p=12, t=3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, p))
    y = z @ rng.normal(size=(p, t)) + 0.1 * rng.normal(size=(n, t))
    return z, y


def test_mixture_kernel_equals_generalised_ridge():
    rng = np.random.default_rng(1)
    z, y = _data()
    b = rng.normal(size=(z.shape[1], 2))  # aux coefficient vectors
    sigma_aux = b @ b.T / 2
    alpha, lam = 0.6, 0.3
    sigma = (1 - alpha) * np.eye(z.shape[1]) + alpha * sigma_aux
    w = tp.generalised_ridge(z, y, sigma, lam)
    k = (1 - alpha) * z @ z.T + alpha * (z @ b) @ (z @ b).T / 2
    dual = np.linalg.solve(k + lam * np.eye(len(z)), y)
    np.testing.assert_allclose(z @ w, k @ dual, atol=1e-8)


def test_loo_matches_brute_force():
    z, y = _data(n=25)
    k = z @ z.T
    lams = np.array([0.01, 1.0])
    fast = tp.loo_errors(k, y, lams)
    slow = np.zeros_like(fast)
    for i in range(len(z)):
        keep = np.arange(len(z)) != i
        for j, lam in enumerate(lams):
            # kernel_predict scales the penalty by the training kernel's mean diagonal;
            # the closed form scales by the full kernel's, so compare at that penalty.
            scale_full = np.trace(k) / len(k)
            scale_sub = np.trace(k[np.ix_(keep, keep)]) / (len(z) - 1)
            pred = tp.kernel_predict(k[np.ix_(keep, keep)], k[i:i + 1, keep], y[keep],
                                     lam * scale_full / scale_sub,
                                     intercept=tp.INTERCEPT * scale_full / scale_sub)
            slow[j] += ((y[i] - pred[0]) ** 2) / len(z)
    np.testing.assert_allclose(fast, slow, rtol=1e-6)


def test_alpha_zero_is_ridge_and_selection_prefers_informative_prior():
    rng = np.random.default_rng(2)
    n, p = 400, 60
    z = rng.normal(size=(n, p))
    direction = rng.normal(size=(p, 1))
    y = z @ direction + 0.5 * rng.normal(size=(n, 1))
    view = tp.as_view(z)
    aux = tp.as_view(z @ direction)  # a perfectly related auxiliary prediction
    lab, test = np.arange(16), np.arange(100, 400)
    base, a = tp.gram(view, lab, test), tp.gram(aux, lab, test)
    k0 = tp.mixture(base, a, 0.0)
    np.testing.assert_allclose(k0[0], base[0])
    cands = [tp.mixture(base, a, al) for al in tp.ALPHAS]
    pred, ci, _ = tp.select_predict(cands, y[lab])
    ridge, _, _ = tp.select_predict([base], y[lab])
    assert tp.ALPHAS[ci[0]] >= 0.5
    assert tp.r2_columns(pred, y[test])[0] > tp.r2_columns(ridge, y[test])[0] + 0.1


def test_views_and_whitening():
    rng = np.random.default_rng(3)
    h = rng.normal(size=(500, 5)) @ rng.normal(size=(5, 8))  # rank 5
    s = tp.whiten(h)
    assert s.shape[1] == 5
    np.testing.assert_allclose(np.cov(s.T, bias=True), np.eye(5), atol=1e-6)
    v = tp.as_view(h)
    np.testing.assert_allclose((v ** 2).sum(1).mean(), 1.0)
    pred, coef, r2 = tp.aux_readouts(h, h[:300, :2] * 2 + 1, np.arange(300))
    assert pred.shape == (500, 2) and np.all(r2 > 0.99)


def test_selection_modes_agree_on_easy_problem():
    rng = np.random.default_rng(4)
    n, p = 300, 40
    z = rng.normal(size=(n, p))
    direction = rng.normal(size=(p, 2))
    y = z @ direction + 0.3 * rng.normal(size=(n, 2))
    base = tp.gram(tp.as_view(z), np.arange(32), np.arange(100, 300))
    aux = tp.gram(tp.as_view(z @ direction), np.arange(32), np.arange(100, 300))
    cands = [tp.mixture(base, aux, a) for a in tp.ALPHAS]
    out = tp.select_predict(cands, y[:32], modes=tp.MODES)
    assert set(out) == set(tp.MODES)
    for pred, ci, lam in out.values():
        assert pred.shape == (200, 2)
        assert np.all(tp.r2_columns(pred, y[100:]) > 0.8)
    ci = out['joint'][1]
    assert ci[0] == ci[1]  # joint mode shares one choice across tasks
