import numpy as np
import torch

from hnc_repr import latent_factors as lf


def small_world():
    return lf.make_world(0, n=600)


def test_world_shapes_and_disjoint_splits():
    w = small_world()
    assert w['x'].shape == (600, 36)
    assert set(w['tasks']) == set(lf.TASKS)
    assert set(np.unique(w['source'])) == {0, 1, 2, 3}
    sp = lf.world_splits(600, 0, steering=64, heldout=100, probe_pool=200)
    assert len(np.intersect1d(sp['pool'], sp['heldout'])) == 0
    assert len(np.intersect1d(sp['pool'], sp['pretrain'])) == 0
    assert len(np.intersect1d(sp['heldout'], sp['pretrain'])) == 0
    assert set(sp['steer']) <= set(sp['pretrain'])


def test_world_is_reproducible():
    a, b = lf.make_world(3, n=200), lf.make_world(3, n=200)
    assert torch.equal(a['x'], b['x'])


def test_tapnet_taps_and_flat_run_match_module():
    torch.manual_seed(0)
    for kind, outputs in (('supervised', 4), ('vime', 2 * 36)):
        m = lf.TapNet(36, width=16, depth=3, rep=8, kind=kind).eval()
        x = torch.randn(10, 36)
        out, z, taps = m(x, return_taps=True)
        assert out.shape == (10, outputs) and z.shape == (10, 8)
        assert [t.shape[1] for t in taps] == [16, 16, 16, 8]
        theta, run = lf.flat(m)
        out2, z2 = run(theta, x)
        assert torch.allclose(out, out2) and torch.allclose(z, z2)
        assert lf.head_spectrum(run, theta).shape == (min(outputs, 8),)


def test_load_theta_roundtrip():
    m = lf.TapNet(5, width=4, depth=2, rep=3)
    theta, _ = lf.flat(m)
    other = lf.TapNet(5, width=4, depth=2, rep=3)
    lf.load_theta(other, theta)
    assert torch.equal(lf.flat(other)[0], theta)


def test_readout_score_prefers_informative_representation():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(400, generator=g)
    t = lf.targets(y.numpy(), 'reg')
    informative = torch.stack([y + 0.1 * torch.randn(400, generator=g),
                               torch.randn(400, generator=g)], 1)
    noise = torch.randn(400, 2, generator=g)
    assert lf.readout_score(informative, t) > 0.9
    assert lf.readout_score(noise, t) < 0.1
    # Differentiable in z.
    z = informative.clone().requires_grad_(True)
    lf.readout_score(z, t).backward()
    assert torch.isfinite(z.grad).all()


def test_affine_r2_and_compare():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(300, 6, generator=g)
    assert lf.affine_r2(a @ torch.randn(6, 6, generator=g) + 3.0, a) > 0.999
    assert lf.affine_r2(torch.randn(300, 6, generator=g), a) < 0.1
    m = lf.TapNet(6, width=8, depth=2, rep=4).eval()
    theta, run = lf.flat(m)
    rep = lf.compare(run, theta, theta, a)
    assert all(abs(r['cka'] - 1) < 1e-5 and r['relative_change'] == 0 for r in rep['taps'])
    assert rep['output_mse'] == 0


def test_preserved_inputs():
    x = torch.randn(20, 36)
    sup = lf.TapNet(36, width=8, depth=2, rep=4)
    vime = lf.TapNet(36, width=8, depth=2, rep=4, kind='vime')
    assert lf.preserved_inputs(sup, x, x, 0) is x
    both = lf.preserved_inputs(vime, x, x, 0)
    assert both.shape == (40, 36) and torch.equal(both[:20], x)


def test_short_walk_preserves_source_function_and_moves():
    w = small_world()
    sp = lf.world_splits(600, 0, steering=64, heldout=100, probe_pool=200)
    x = w['x']
    m, info = lf.train_anchor(x[sp['pretrain']], w['source'][sp['pretrain']], width=16, depth=2,
                              rep=8, steps=50, seed=0)
    assert info['train_seconds'] > 0
    theta0, run = lf.flat(m)
    steer = x[sp['steer']]
    output = lambda t: run(t, steer)[0]
    target = output(theta0).detach()
    tg = {'s2': lf.targets(w['tasks']['s2'][sp['steer']], 'reg')}
    for spec in ('readout:s2', 'random', 'residual', 'select:s2:s2'):
        objective = lf.make_objective(run, steer, spec, steer_targets=tg,
                                      existing=run(theta0, steer)[1].detach())
        theta, saved, log = lf.walk(theta0, output, target, objective, steps=3,
                                    checkpoints=(0, 3), generator=torch.Generator().manual_seed(0),
                                    accept='drift', step_size=0.05, tolerance=1e-3, cg_steps=10,
                                    damping=1e-2)
        assert set(saved) == {0, 3} and len(log) == 3
        assert float((output(theta) - target).square().mean() / 2) <= 1e-3 + 1e-9
        assert not torch.equal(theta, theta0)


def test_driver_smoke(tmp_path, monkeypatch):
    from hnc_repr.experiments import latent_factors as drv
    orig_world, orig_splits = drv.make_world, drv.world_splits
    monkeypatch.setattr(drv, 'make_world', lambda seed: orig_world(seed, n=900))
    monkeypatch.setattr(drv, 'world_splits', lambda n, seed, steering: orig_splits(
        n, seed, steering=32, heldout=150, probe_pool=300))
    monkeypatch.setattr(drv, 'ARCH', dict(width=8, depth=2, rep=4))
    monkeypatch.setattr(drv, 'ANCHOR_STEPS', 20)
    monkeypatch.setattr(drv, 'INDEPENDENT', 2)
    monkeypatch.setattr(drv, 'STEPS', 2)
    monkeypatch.setattr(drv, 'CHECKPOINTS', (1, 2))
    monkeypatch.setattr(drv, 'REPEATS', 2)
    monkeypatch.setattr(drv, 'BUDGETS', (16, None))
    monkeypatch.setattr(drv, 'SOLVER', dict(damping=1e-2, cg_steps=5, step_size=0.05,
                                            tolerance=1e-2, restore_steps=2))
    monkeypatch.setattr(drv, 'WALKS', {
        'supervised': {'random': ('random', 'drift', 2), 'readout_s2': ('readout:s2', 'drift', 1)},
        'vime': {'residual': ('residual', 'drift', 1)}})
    runs, out = str(tmp_path / 'runs'), str(tmp_path / 'out')
    drv.main(['anchors', '--workers', '1', '--seeds', '0', '--runs', runs])
    drv.main(['walks', '--workers', '1', '--seeds', '0', '--runs', runs])
    drv.main(['probe', '--workers', '1', '--seeds', '0', '--runs', runs])
    import json
    from pathlib import Path
    res = json.loads((Path(runs) / 'seed0' / 'probe_A.json').read_text())
    assert 'anchor+random2' in res['scores'] and 'readout_s2@1' in res['scores']
    assert 's2/l16' in res['scores']['anchor']
    assert 'readout_s2/m0/s2' in res['diagnostics']
    drv.main(['analyze', '--seeds', '0', '--runs', runs, '--out', out])
    assert (Path(out) / 'summary.json').exists() and (Path(out) / 'tables.md').exists()
