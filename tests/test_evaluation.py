import numpy as np
import pytest
from hnc_repr.evaluation import BlockTransform, sample_label_budget, select_c, tuned_probe
from hnc_repr.experiments.h1_sweep import DEFAULTS, load, run_job, wide_shape


def test_label_budget_covers_classes_and_size():
    y = np.array([0] * 90 + [1] * 8 + [2] * 2)
    for seed in range(20):
        idx = sample_label_budget(y, 10, np.random.default_rng(seed))
        assert len(idx) == 10 and len(set(idx)) == 10
        counts = np.bincount(y[idx], minlength=3)
        assert (counts >= 2).all()


def test_label_budget_full_and_too_small():
    y = np.array([0, 1] * 10)
    assert (sample_label_budget(y, None, np.random.default_rng(0)) == np.arange(20)).all()
    assert len(sample_label_budget(y, 50, np.random.default_rng(0))) == 20
    with pytest.raises(ValueError):
        sample_label_budget(y, 3, np.random.default_rng(0))


def test_block_transform_pca_capped_by_rows():
    rng = np.random.default_rng(0)
    blocks = [rng.normal(size=(12, 16)), rng.normal(size=(12, 16))]
    tf = BlockTransform(dimension=16).fit(blocks)
    assert tf.transform(blocks).shape == (12, 11)
    assert BlockTransform().fit(blocks).transform(blocks).shape == (12, 32)


def test_select_c_ignores_test_rows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 5)); y = (x[:, 0] > 0).astype(int)
    t = rng.normal(size=(30, 5)); yt = (t[:, 0] > 0).astype(int)
    a = tuned_probe([x], [t], y, yt, seed=0)
    b = tuned_probe([x], [t * 100 + 7], y, 1 - yt, seed=0)
    assert a['c'] == b['c'] == select_c([x], y, seed=0)


def test_tuned_probe_metrics_on_separable_data():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 3)); y = (x[:, 0] + .1 * x[:, 1] > 0).astype(int)
    out = tuned_probe([x[:100]], [x[100:]], y[:100], y[100:], seed=0)
    assert out['accuracy'] > .9 and out['auroc'] > .95 and out['log_loss'] < .4
    assert out['dimension'] == 3


def test_wide_shape_and_synthetic_test_size():
    assert wide_shape(8, DEFAULTS) == (192, 144)
    raw, y = load('synthetic', 0)
    assert len(raw) == len(y) and int(len(raw) * .15) >= 500


def test_run_job_smoke():
    cfg = dict(DEFAULTS, pretrain_steps=3, steps=1, cg_steps=2)
    res = run_job(('breast-cancer', 0, ['random'], [1], [16, None], 1, cfg))
    metrics = res['results']['16']['metrics']
    for name in ['raw', 'anchor', 'anchor_dup/m1', 'independent/m1', 'wide/m1', 'hnc:random/m1', 'hnc_pca:random/m1']:
        assert 0 <= metrics[name]['accuracy'] <= 1
    assert metrics['hnc_pca:random/m1']['dimension'] <= 15
    assert res['results']['full']['labels'] == res['split_sizes']['probe_train']
    assert len(res['member_metrics']['random']) == 1


def test_paired_interval():
    from hnc_repr.experiments.h1_report import paired
    mean, lo, hi, n = paired([1., 2., 3., 4., 5.], [0., 1., 2., 3., 4.])
    assert (mean, lo, hi, n) == (1., 1., 1., 5)
    mean, lo, hi, _ = paired([1., 0., 2.], [0., 0., 0.])
    assert lo < mean == 1. < hi
