import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge
from hnc_repr.controls import noisy_copies, random_bank
from hnc_repr.novelty import relative_difference
from hnc_repr.readouts import (WeightedTransform, combined_linear_kernel, novel_components,
                               pca_compress, three_block, two_penalty, weight_grid, weighted_probe)


def _data(seed=0, n=400, d=8):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, d))
    extra = rng.normal(size=(n, 1))
    y = (a[:, 0] + 1.5 * extra[:, 0] > 0).astype(int)
    return rng, a, extra, y


def test_novel_components_affine_member_is_empty_and_new_signal_survives():
    rng, a, extra, _ = _data()
    affine = a @ rng.normal(size=(8, 8)) + 3.0
    new = np.concatenate([a[:, :4], extra], axis=1)
    novel, info = novel_components(a[:200], [affine[:200], new[:200]], a[200:],
                                   [affine[200:], new[200:]])
    assert novel.shape == (200, 8 + 5)
    frac = info['novel_variance_fraction']
    assert frac[0] < 1e-3
    # One of five columns is new: about a fifth of the standardised variance is left.
    assert 0.12 < frac[1] < 0.28
    assert np.abs(novel[:, :8]).max() < 0.05


def test_zero_novel_block_falls_back_to_anchor_probe():
    rng, a, _, y = _data()
    tr, te = np.arange(100), np.arange(200, 400)
    zero = np.zeros((400, 8))
    ref = weighted_probe([a[tr]], [a[te]], y[tr], y[te], modes=('standard',), grids=((1.0,),),
                         task='classification')
    res = two_penalty(a[tr], zero[tr], a[te], zero[te], y[tr], y[te], task='classification')
    assert res['weights'][-1] == 0.0
    assert res['accuracy'] == pytest.approx(ref['accuracy'])


def test_two_penalty_uses_informative_novel_block():
    rng, a, extra, y = _data(1, n=800)
    member = np.concatenate([a, extra], axis=1)
    novel, _ = novel_components(a[:300], [member[:300]], a[300:], [member[300:]])
    aa, yy = a[300:], y[300:]
    tr, te = np.arange(200), np.arange(250, 500)
    base = weighted_probe([aa[tr]], [aa[te]], yy[tr], yy[te], modes=('standard',),
                          grids=((1.0,),), task='classification')
    res = two_penalty(aa[tr], novel[tr], aa[te], novel[te], yy[tr], yy[te], task='classification')
    assert res['weights'][-1] > 0
    assert res['accuracy'] > base['accuracy'] + 0.05


def test_regression_and_three_block_run():
    rng, a, extra, _ = _data(2)
    y = a[:, 0] + extra[:, 0] + 0.1 * rng.normal(size=400)
    raw = rng.normal(size=(400, 3))
    tr, te = np.arange(150), np.arange(200, 400)
    res = two_penalty(a[tr], extra[tr], a[te], extra[te], y[tr], y[te], task='regression')
    assert res['weights'][-1] > 0 and res['r2'] > 0.8
    res3 = three_block(raw[tr], a[tr], extra[tr], raw[te], a[te], extra[te], y[tr], y[te],
                       task='regression', raw_weights=(1.0,))
    assert len(res3['weights']) == 3 and res3['r2'] > 0.7


def test_weight_grid_prefers_small_extra_weights():
    combos = weight_grid(((1.0,), (0.0, 2.0, 0.5)))
    assert combos[0] == (1.0, 0.0) and combos[-1] == (1.0, 2.0)


def test_combined_kernel_matches_weighted_features():
    rng = np.random.default_rng(3)
    a, n, y = rng.normal(size=(50, 4)), rng.normal(size=(50, 3)), rng.normal(size=50)
    alpha, lam = 0.3, 0.7
    k = combined_linear_kernel(a, n, alpha)
    dual = np.linalg.solve(k + lam * np.eye(50), y)
    pred_kernel = k @ dual
    x = np.concatenate([a, np.sqrt(alpha) * n], axis=1)
    pred_primal = Ridge(alpha=lam, fit_intercept=False).fit(x, y).predict(x)
    assert np.allclose(pred_kernel, pred_primal, atol=1e-8)


def test_centre_mode_keeps_small_blocks_small():
    x = np.random.default_rng(4).normal(size=(30, 4)) * 1e-3
    tf = WeightedTransform(('centre',)).fit([x])
    assert np.abs(tf.parts([x])[0]).max() < 1e-2
    tf = WeightedTransform(('standard',)).fit([x])
    assert tf.parts([x])[0].std() == pytest.approx(0.5, rel=1e-6)    # unit variance / sqrt(4)


def test_pca_compress_shape():
    rng = np.random.default_rng(5)
    u = [rng.normal(size=(100, 6)), rng.normal(size=(100, 6))]
    r = [rng.normal(size=(20, 6)), rng.normal(size=(20, 6))]
    assert pca_compress(u, r, 6).shape == (20, 6)


def test_noisy_copies_scale_and_relative_difference():
    z = np.random.default_rng(6).normal(size=(40, 5))
    copies = noisy_copies(z, 0.3, 3, seed=1)
    assert len(copies) == 3
    for c in copies:
        assert relative_difference(c, z) == pytest.approx(0.3)
    assert not np.allclose(copies[0], copies[1])
    with pytest.raises(ValueError):
        noisy_copies(z, -1, 1, 0)


def test_random_bank_stays_within_tolerance_and_stops_at_target():
    torch.manual_seed(0)
    x = torch.randn(32, 3)
    w = torch.randn(3, 2)
    theta = torch.randn(3 * 2 + 4)

    def output(t):
        return torch.tanh(x @ t[:6].reshape(3, 2)) * t[6:8] + t[8:10]
    target = output(theta).detach()
    drift = lambda t: float((output(t) - target).square().mean())  # noqa: E731
    res = random_bank(theta, output, target, 2, steps=6, step_size=0.05, tolerance=1e-3,
                      generator=torch.Generator().manual_seed(0), snapshots=[2])
    assert len(res['members']) == 2 and set(res['snapshots']) == {2, 6}
    for t in res['members']:
        assert drift(t) / 2 <= 1e-3 + 1e-9
        assert not torch.equal(t, theta)
    stop = random_bank(theta, output, target, 1, steps=50, step_size=0.5, tolerance=1e-1,
                       generator=torch.Generator().manual_seed(0), drift=drift, target_drift=1e-6)
    assert stop['stopped_at'][0] < 50
    with pytest.raises(ValueError):
        random_bank(theta, output, target, 1, steps=2, step_size=0.1, tolerance=1e-3, drift=drift)
    del w


def test_make_splits_budgets_cover_classes():
    from hnc_repr.experiments.anchor_prior_probes import make_splits
    y = np.repeat(np.arange(4), 30)
    splits = make_splits(y, 'classification', 0, 3, (16, 64, 256))
    for train, test, subsets in splits:
        assert len(np.intersect1d(train, test)) == 0
        assert set(subsets) == {'full', 'l16'}       # 64 and 256 exceed the 60 training rows
        assert len(subsets['l16']) == 16 and set(y[subsets['l16']]) == {0, 1, 2, 3}
    reg = make_splits(np.arange(100.0), 'regression', 0, 2, (16,))
    assert len(reg[0][2]['l16']) == 16
