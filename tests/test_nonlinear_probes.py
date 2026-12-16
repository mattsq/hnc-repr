import numpy as np
import pytest

from hnc_repr import nonlinear_probes as nl
from hnc_repr.experiments import nonlinear_probes as drv


def _data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4))
    anchor = np.tanh(z @ rng.normal(size=(4, 12)))
    y_cls = ((z[:, 0] * z[:, 1]) > 0).astype(int)          # XOR-like: not linearly separable
    y_reg = np.sin(2 * z[:, 0]) + z[:, 1] ** 2
    return z, anchor, y_cls, y_reg


def _split(blocks, n):
    tr, te = np.arange(n // 2), np.arange(n // 2, n)
    return [b[tr] for b in blocks], [b[te] for b in blocks], tr, te


def test_kernel_probe_is_duplication_invariant():
    z, a, y, _ = _data()
    tr_b, te_b, tr, te = _split([a], len(a))
    one = nl.kernel_probe(tr_b, te_b, y[tr], y[te], classification=True)
    five = nl.kernel_probe(tr_b * 5, te_b * 5, y[tr], y[te], classification=True)
    assert one == five


def test_kernel_and_mlp_beat_chance_on_nonlinear_target():
    z, _, y, _ = _data(n=400)
    tr_b, te_b, tr, te = _split([z], len(z))
    assert nl.kernel_probe(tr_b, te_b, y[tr], y[te], classification=True)['score'] > 0.8
    assert nl.mlp_probe(tr_b, te_b, y[tr], y[te], classification=True)['score'] > 0.75


def test_regression_paths_return_r2():
    z, _, _, y = _data(n=400)
    tr_b, te_b, tr, te = _split([z], len(z))
    k = nl.kernel_probe(tr_b, te_b, y[tr], y[te], classification=False)
    m = nl.mlp_probe(tr_b, te_b, y[tr], y[te], classification=False)
    assert k['score'] > 0.6 and m['score'] > 0.3
    assert set(m['params']) == {'penalty', 'epochs'}


def test_anchor_kernel_with_zero_weight_is_anchor_kernel():
    z, a, y, _ = _data()
    member = np.random.default_rng(1).normal(size=a.shape)
    tr_b, te_b, tr, te = _split([a, member], len(a))
    anchor_only = nl.kernel_probe(tr_b[:1], te_b[:1], y[tr], y[te], classification=True)
    centred = nl.anchor_kernel_probe(tr_b, te_b, y[tr], y[te], classification=True, weights=(0.0,))
    assert centred['score'] == pytest.approx(anchor_only['score'])
    with pytest.raises(ValueError):
        nl.anchor_kernel_probe(tr_b[:1], te_b[:1], y[tr], y[te], classification=True)


def test_anchor_kernel_duplicated_member_matches_anchor():
    z, a, y, _ = _data()
    tr_b, te_b, tr, te = _split([a, a, a], len(a))
    anchor_only = nl.kernel_probe(tr_b[:1], te_b[:1], y[tr], y[te], classification=True)
    dup = nl.anchor_kernel_probe(tr_b, te_b, y[tr], y[te], classification=True)
    assert dup['score'] == pytest.approx(anchor_only['score'])


def test_low_label_classification_runs():
    z, a, y, _ = _data()
    idx = np.r_[np.where(y == 0)[0][:8], np.where(y == 1)[0][:8]]
    te = np.setdiff1d(np.arange(len(y)), idx)
    for fn in (nl.kernel_probe, nl.mlp_probe):
        r = fn([a[idx]], [a[te]], y[idx], y[te], classification=True)
        assert 0.0 <= r['score'] <= 1.0


def test_feature_sets_layout():
    rng = np.random.default_rng(0)
    f = {f'anchor_tap{k}': rng.normal(size=(10, 4)) for k in range(1, 5)}
    for name, k in (('residual', 4), ('random', 4), ('independent', 4), ('long', 2)):
        f.update({f'{name}_m{i + 1}': rng.normal(size=(10, 4)) for i in range(k)})
    f['wide'], f['random_encoder'] = rng.normal(size=(10, 8)), rng.normal(size=(10, 4))
    sets = drv.feature_sets(f)
    assert len(sets['residual_4']) == 5 and len(sets['long_2']) == 3 and len(sets['residual_2']) == 3
    assert sets['anchor_all'][0].shape == (10, 16)
    assert all(b is f['anchor_tap4'] for b in sets['duplicate_4'])
    assert set(drv.MULTI) <= set(sets)
