import numpy as np

from hnc_repr import residual_banks as rb


def toy(n=600, d=40, tasks=6, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, d))
    f = np.tanh(h[:, :4] @ rng.normal(size=(4, 3)))
    y = f @ rng.normal(size=(3, tasks)) + 0.5 * np.sin(h[:, 4:6] @ rng.normal(size=(2, tasks)))
    return h.astype(np.float32), (y - y.mean(0)) / y.std(0)


def test_oof_residuals_shape_and_shrink():
    h, y = toy()
    r = rb.oof_residuals(h[:, :10], y, folds=4)
    assert r.shape == y.shape
    assert r.var(0).mean() < y.var(0).mean()


def test_oof_residuals_are_out_of_fold():
    # Pure noise features: out-of-fold residuals must not shrink much below y.
    rng = np.random.default_rng(1)
    z = rng.normal(size=(200, 150))
    y = rng.normal(size=(200, 3))
    r = rb.oof_residuals(z, y, folds=5)
    assert r.var(0).mean() > 0.9 * y.var(0).mean()


def test_extra_aux_tasks_standardised_and_deterministic():
    u = np.random.default_rng(0).normal(size=(500, 8))
    a = rb.extra_aux_tasks(0, u, 5)
    b = rb.extra_aux_tasks(0, u, 5)
    assert a.shape == (500, 5) and np.allclose(a, b)
    assert np.allclose(a.mean(0), 0, atol=1e-8) and np.allclose(a.std(0), 1)
    assert not np.allclose(a, rb.extra_aux_tasks(1, u, 5))


def test_banks_share_first_member_and_grow():
    h, y = toy()
    tr, va = slice(0, 400), slice(400, 600)
    kw = dict(members=3, rep=2, steps=200, eval_every=50)
    res, st_r = rb.residual_bank(h[tr], y[tr], h[va], y[va], **kw)
    ind, st_i = rb.independent_bank(h[tr], y[tr], h[va], y[va], **kw)
    assert len(res) == 3 and len(st_r) == 3
    assert np.allclose(rb.embed(res[0], h), rb.embed(ind[0], h))
    assert rb.bank_features(res, h).shape == (600, 6)
    assert [s['dims'] for s in st_r] == [2, 4, 6]
    # Later members fit residuals, whose variance is below the tasks' variance.
    assert st_r[1]['fit_target_var'] < st_r[0]['fit_target_var']
    assert st_i[1]['fit_target_var'] == st_i[0]['fit_target_var']
    assert st_r[-1]['aux_val_r2'] >= st_r[0]['aux_val_r2'] - 0.05


def test_residual_bank_with_init_features():
    h, y = toy()
    tr, va = slice(0, 400), slice(400, 600)
    init = (h[tr, :3].astype(float), h[va, :3].astype(float))
    bank, st = rb.residual_bank(h[tr], y[tr], h[va], y[va], 2, 2, steps=100, eval_every=50,
                                init=init)
    assert rb.bank_features(bank, h).shape == (600, 4)
    assert st[0]['fit_target_var'] < float(y[tr].var(0).mean())


def test_fit_adapter_keeps_best_checkpoint():
    h, y = toy()
    ad, info = rb.fit_adapter(h[:400], y[:400], h[400:], y[400:], 3, steps=200, eval_every=50)
    assert info['best_step'] in (50, 100, 150, 200)
    assert rb.embed(ad, h).shape == (600, 3)


def test_crossfit_residuals_are_larger_than_in_sample():
    h, y = toy()
    tr, va = slice(0, 400), slice(400, 600)
    kw = dict(members=2, rep=2, hidden=16, steps=150, eval_every=50)
    _, st_in = rb.residual_bank(h[tr], y[tr], h[va], y[va], **kw)
    bank, st_cf = rb.crossfit_residual_bank(h[tr], y[tr], h[va], y[va], **kw)
    assert len(bank) == 2 and rb.bank_features(bank, h).shape == (600, 4)
    # Member-level cross-fitting removes the in-sample optimism of the first member.
    assert st_cf[1]['fit_target_var'] >= st_in[1]['fit_target_var']
