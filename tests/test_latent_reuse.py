import numpy as np
import torch

from hnc_repr import adaptation as ad
from hnc_repr.experiments import latent_reuse as lr
from hnc_repr.latent_factors import flat
from hnc_repr.reuse_world import (features, make_world, output_scales, random_relu_features,
                                  ridge_probe_scores, splits, train_regressor)


def small_world():
    w = make_world(0, n=3000)
    s = splits(3000, 0, pretrain=1500, aux=400, aux_val=200, pool=300, test=500)
    return w, s


def test_world_shapes_and_disjoint_splits():
    w, s = small_world()
    assert w['x'].shape == (3000, 128)
    assert w['source'].shape == (3000, 6) and w['aux'].shape == (3000, 6)
    assert w['target'].shape == (3000, 8)
    assert np.allclose(w['target'].mean(0), 0, atol=1e-8)
    idx = np.concatenate(list(s.values()))
    assert len(idx) == len(set(idx.tolist()))


def test_relatedness_changes_tasks_not_columns():
    a = make_world(1, n=500)
    b = make_world(1, n=500, relatedness='low')
    assert torch.equal(a['x'], b['x'])
    assert np.allclose(a['source'], b['source'])
    assert not np.allclose(a['target'], b['target'])


def test_output_scales():
    s = output_scales(100.0)
    assert torch.isclose(s[-1] / s[0], torch.tensor(100.0))
    assert torch.allclose(output_scales(1.0), torch.ones(6))


def test_probe_and_random_features():
    w, s = small_world()
    f = random_relu_features(w['x'].numpy(), 32)
    r = ridge_probe_scores(f[s['pool']], w['target'][s['pool']], f[s['test']],
                           w['target'][s['test']], [16, 64], resplits=2)
    assert set(r) == {16, 64} and len(r[64][1]) == 8


def tiny_anchor(w, s):
    return train_regressor(w['x'][s['pretrain']], w['source'][s['pretrain']], rep=8, width=32,
                           depth=2, steps=100)[0]


def test_hnc_walk_respects_tolerance_on_preserved_rows():
    w, s = small_world()
    model = tiny_anchor(w, s)
    xa, ya = w['x'][s['aux']][:128], w['aux'][s['aux']][:128]
    scales = output_scales(10.0)
    theta0, run = flat(model)
    ref = run(theta0, xa)[0].detach()
    cands = list(ad.hnc_walk(model, xa, ya, scales, steps=4, every=2, step_size=0.1,
                             rel_tolerance=1e-2, cg_steps=10))
    assert [m['step'] for _, m in cands] == [0, 2, 4]
    for theta, _ in cands:
        with torch.no_grad():
            assert ad.relative_drift(run(theta, xa)[0], ref, scales) <= 1e-2 + 1e-6
    nocurv = list(ad.hnc_walk(model, xa, ya, scales, steps=2, every=1, step_size=0.1,
                              curvature=False))
    assert nocurv[-1][1]['method'] == 'hnc_nocurv'


def test_finetune_and_auglag_yield_candidates():
    w, s = small_world()
    model = tiny_anchor(w, s)
    xa, ya = w['x'][s['aux']], w['aux'][s['aux']]
    c = list(ad.finetune(model, xa, ya, output_scales(1.0), lam=10.0, steps=20, every=10))
    assert [m['step'] for _, m in c] == [0, 10, 20] and c[-1][1]['method'] == 'distill'
    c = list(ad.finetune(model, xa, ya, output_scales(1.0), eps=1e-3, steps=20, every=20,
                         dual_every=10))
    assert c[-1][1]['method'] == 'auglag' and c[-1][1]['multiplier'] >= 0
    assert list(ad.finetune(model, xa, ya, output_scales(1.0), steps=10,
                            every=10))[-1][1]['method'] == 'auxft'


def test_frozen_adapter_and_features():
    w, s = small_world()
    model = tiny_anchor(w, s)
    o, z, taps = features(model, w['x'], chunk=1000)
    assert o.shape == (3000, 6) and z.shape == (3000, 8) and len(taps) == 2
    h = np.concatenate(taps + [z], 1)
    adp, _ = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], 4, hidden=16, steps=20)
    assert ad.embed(adp, h).shape == (3000, 4)


def test_relative_drift():
    a = torch.randn(10, 6)
    assert ad.relative_drift(a, a, output_scales(10.0)) == 0.0
    assert abs(ad.relative_drift(2 * a, a, torch.ones(6)) - 1.0) < 1e-6


def test_select_respects_threshold():
    cands = [{'drift_val': 0.0, 'aux_val': 0.1}, {'drift_val': 5e-3, 'aux_val': 0.5},
             {'drift_val': 5e-2, 'aux_val': 0.9}]
    assert lr.select(cands, 1e-2)['aux_val'] == 0.5
    assert lr.select(cands, 1e-3)['aux_val'] == 0.1
    assert lr.select(cands[1:], 1e-3) is None
