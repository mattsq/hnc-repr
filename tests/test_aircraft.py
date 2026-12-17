import numpy as np
import torch

from hnc_repr import aircraft as ac
from hnc_repr.experiments import aircraft_cruise as exp


def test_simulator_shapes_and_physics_ordering():
    d = ac.simulate(60, seed=0, rows_per_flight=10)
    assert d['x'].shape == (600, len(ac.COLUMNS))
    assert set(np.unique(d['setting'])) <= {0, 1, 2, 3}
    # Settings are evenly spaced along the curve: faster setting, higher Mach and fuel flow.
    mach = [d['mach'][d['setting'] == k].mean() for k in range(4)]
    assert all(a < b for a, b in zip(mach, mach[1:]))
    assert np.all(d['m_hs'] > d['m_mr'])
    pos = d['position']
    for k in range(4):
        assert abs(np.median(pos[d['setting'] == k]) - k / 3) < 0.15
    # One setting per flight.
    for f in np.unique(d['flight']):
        assert len(np.unique(d['setting'][d['flight'] == f])) == 1


def test_simulator_is_reproducible():
    a, b = ac.simulate(5, seed=3, rows_per_flight=4), ac.simulate(5, seed=3, rows_per_flight=4)
    assert np.array_equal(a['x'], b['x'])


def test_max_range_mach_maximises_specific_range():
    w, p, t = np.array([65e3]), np.array([23842.0]), np.array([218.8])
    m_mr, m_hs = ac.target_mach(w, p, t)
    sr = lambda m: ac.specific_range(np.array([m]), w, p, t)[0]
    assert sr(m_mr[0]) >= sr(m_mr[0] + 0.02) and sr(m_mr[0]) >= sr(m_mr[0] - 0.02)
    assert m_hs[0] > m_mr[0]


def test_evenly_spaced_labels():
    time = np.random.default_rng(0).permutation(100).astype(float)
    idx = ac.evenly_spaced(time, 10)
    assert len(np.unique(idx)) == 10
    assert np.allclose(np.diff(np.sort(time[idx])), 10)


def test_world_splits_are_disjoint_by_flight():
    w = exp.World(0, flights=60)
    f = w.d['flight']
    groups = [set(f[w.idx[k]]) for k in ('pretrain', 'labelled', 'test')]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    assert set(w.idx['steer']) <= set(w.idx['pretrain'])
    lab = w.labels(32, 1)
    assert set(lab) <= set(w.idx['labelled']) and len(lab) == 32


def test_regressor_anchor_learns_tas_and_fuel_flow():
    w = exp.World(1, flights=80)
    pre = w.idx['pretrain']
    m = exp.train_regressor(w.cond[pre], w.out[pre], steps=150, width=32, depth=2, rep=8)
    with torch.no_grad():
        pred = m(w.cond[pre])[0]
    r2 = 1 - (pred - w.out[pre]).square().mean(0) / w.out[pre].var(0)
    assert pred.shape[1] == 2 and float(r2.min()) > 0.5


def test_variants_feed_the_right_columns():
    w = exp.World(2, flights=40)
    assert w.inputs('tasff').shape[1] == 4 and w.targets('tasff').shape[1] == 2
    assert w.inputs('ff5').shape[1] == 5 and w.targets('ff5').shape[1] == 1
    # TAS (column 4) is an input of both rerun variants.
    assert torch.equal(w.inputs('ff5')[:, 4], w.z[:, 4])
    assert torch.equal(w.inputs('mask6'), w.z)
    for v in exp.VARIANTS:
        m = exp.new_model(0, v)
        out, z = m(w.inputs(v)[:5])
        assert z.shape == (5, exp.ARCH['rep'])
    assert set(exp.walks_for('ff5')) >= {'steer_l1000', 'steer_l64', 'residual', 'random_matched'}
    assert 'steer_l256' in exp.walks_for('tasff')
