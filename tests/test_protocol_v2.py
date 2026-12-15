import json
import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from hnc_repr.controls import control_set, encoder, pretrain_independent, pretrain_wide, wide_shape
from hnc_repr.evaluation import BlockTransform, tuned_probe
from hnc_repr.novelty import check_disjoint, novelty, novelty_report
from hnc_repr.probes import FeatureTransform, fit_logistic, probe


def data(seed=0, n=120, d=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * rng.uniform(0.5, 5, size=d)
    y = (x[:, 0] / x[:, 0].std() + 0.5 * rng.normal(size=n) > 0).astype(int)
    return x[:80], x[80:], y[:80], y[80:]


def decision(blocks_tr, blocks_te, y, scaling, c):
    tf = FeatureTransform(scaling).fit(blocks_tr)
    return fit_logistic(tf.transform(blocks_tr), y, c, 0).decision_function(tf.transform(blocks_te))


def test_total_scaling_is_duplication_invariant():
    xtr, xte, ytr, _ = data()
    one = decision([xtr], [xte], ytr, 'total', 1.0)
    for k in (2, 5):
        many = decision([xtr] * k, [xte] * k, ytr, 'total', 1.0)
        np.testing.assert_allclose(one, many, atol=1e-4)


@pytest.mark.parametrize('scaling', ['block', 'global'])
def test_other_scalings_reward_duplication(scaling):
    # k copies weaken the effective L2 penalty by k, so margins grow.
    xtr, xte, ytr, _ = data()
    one = decision([xtr], [xte], ytr, scaling, 0.05)
    many = decision([xtr] * 4, [xte] * 4, ytr, scaling, 0.05)
    assert np.abs(many).mean() > 1.5 * np.abs(one).mean()


def test_legacy_probe_reachable():
    xtr, xte, ytr, yte = data(1)
    blocks_tr, blocks_te = [xtr[:, :2], xtr[:, 2:]], [xte[:, :2], xte[:, 2:]]
    xs, ts = [], []
    for a, b in zip(blocks_tr, blocks_te):
        s = StandardScaler().fit(a)
        xs.append(s.transform(a) / np.sqrt(a.shape[1])); ts.append(s.transform(b) / np.sqrt(a.shape[1]))
    old = LogisticRegression(C=1., max_iter=2000, random_state=0).fit(np.hstack(xs), ytr)
    expected = float((old.predict(np.hstack(ts)) == yte).mean())
    assert probe(blocks_tr, blocks_te, ytr, yte, scaling='block', c=1.0) == expected
    np.testing.assert_allclose(BlockTransform().fit(blocks_tr).transform(blocks_te), np.hstack(ts))


def test_default_probe_is_tuned_total_and_validates_arguments():
    xtr, xte, ytr, yte = data(2)
    acc = probe([xtr], [xte], ytr, yte)
    assert 0.5 < acc <= 1.0
    assert probe([xtr] * 3, [xte] * 3, ytr, yte) == pytest.approx(acc, abs=0.03)
    assert tuned_probe([xtr], [xte], ytr, yte)['accuracy'] == pytest.approx(acc, abs=0.03)
    with pytest.raises(ValueError):
        probe([xtr], [xte], ytr, yte, c='auto')
    with pytest.raises(ValueError):
        probe([xtr], [xte], ytr, yte, scaling='per-block')


def test_novelty_helpers():
    torch.manual_seed(0)
    rows_a, rows_b = torch.randn(200, 5), torch.randn(150, 5)
    w1, w2 = torch.randn(5, 3), torch.randn(5, 3)
    f1, f2 = (lambda x: x @ w1), (lambda x: x @ w2)
    assert novelty(f1, [f1], rows_b) < 1e-3
    report = novelty_report(f2, [f1], rows_a, rows_b, steering_index=np.arange(200),
                            heldout_index=np.arange(200, 350))
    assert set(report) == {'novelty_in_sample', 'novelty_out_of_sample', 'novelty_in_over_out'}
    assert report['novelty_out_of_sample'] > 0.1
    with pytest.raises(ValueError):
        check_disjoint([1, 2, 3], [3, 4])
    with pytest.raises(ValueError):
        novelty(f1, [], rows_a)


def test_controls():
    a, r, i1, i2, w = (np.zeros((4, d)) for d in (16, 5, 16, 16, 48))
    reps = control_set(a, raw=r, independent=[i1, i2], wide={2: w}, member_counts=(2, 4))
    assert len(reps['duplicate/m2']) == 3 and len(reps['duplicate/m4']) == 5
    assert reps['raw+anchor'][0] is r and reps['independent/m2'][1] is i1
    assert 'independent/m4' not in reps and 'wide/m4' not in reps
    assert wide_shape(4, 64, 16) == (143, 80)
    pool = torch.randn(64, 5)
    kw = dict(width=8, embedding=4, steps=3, corruption=0.3, seed=0)
    models, times = pretrain_independent(pool, 2, **kw)
    assert len(models) == len(times) == 2
    wide, _ = pretrain_wide(pool, 2, **kw)
    assert encoder(wide)(pool).shape == (64, 12)
    assert encoder(models[0])(pool).shape == (64, 4)


def test_protocol_v2_smoke(tmp_path):
    from hnc_repr.experiments import protocol_v2 as p
    cfg = dict(p.DEFAULTS, members=2, steps=2, pretrain_steps=20, repeats=1, e5_draws=1)
    p.run_unit(('breast-cancer', 0, cfg, str(tmp_path)))
    u = json.loads(next((tmp_path / 'raw').glob('*.json')).read_text())
    assert set(u['scores']['anchor']) == set(p.VARIANTS)
    assert 'residual/m2' in u['scores'] and 'wide/m2' in u['scores']
    m = u['members']['residual'][0]
    assert {'novelty_in_sample', 'novelty_out_of_sample', 'cg_relative_residual_mean'} <= set(m)
    summary = p.analyze(str(tmp_path))
    assert (tmp_path / 'tables.md').exists() and summary['cells']


def test_numeric_c_without_scaling_keeps_round1_probe():
    xtr, xte, ytr, yte = data(3)
    with pytest.warns(FutureWarning):
        legacy = probe([xtr, xtr], [xte, xte], ytr, yte, c=0.05)
    assert legacy == probe([xtr, xtr], [xte, xte], ytr, yte, c=0.05, scaling='block')
