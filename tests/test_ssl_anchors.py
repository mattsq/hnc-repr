import numpy as np
import pytest
import torch

from hnc_repr.core import continuation_step
from hnc_repr.pretraining import ENCODER_SIZES, PretrainConfig, pretrain_strong
from hnc_repr.ssl_anchors import (OBJECTIVES, SSLConfig, SSLEncoder, affine_r2, barlow_loss,
                                  decoder_jacobian_rank, effective_rank, preserved_rows,
                                  pretrain_ssl, tap, vicreg_loss)
from hnc_repr.tabular import functional_model
from hnc_repr.experiments import ssl_anchors as driver


def _pool(n=160, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 2, generator=g)
    return torch.cat([base, base @ torch.randn(2, d - 2, generator=g)], dim=1)


SMALL = dict(width=16, blocks=3, projector=4)


@pytest.mark.parametrize('objective', OBJECTIVES)
def test_encoder_shapes_and_functional_model(objective):
    cfg = SSLConfig(objective=objective, **SMALL)
    torch.manual_seed(0)
    model = SSLEncoder(6, cfg)
    x = torch.randn(5, 6)
    out, z = model(x)
    assert z.shape == (5, 3 * 16)
    assert out.shape == (5, 12 if objective in ('vime', 'random') else 4)
    if objective == 'scarf':
        assert torch.allclose(out.norm(dim=1), torch.ones(5), atol=1e-5)
    theta, run = functional_model(model)
    out2, z2 = run(theta, x)
    assert torch.allclose(out, out2) and torch.allclose(z, z2)
    # Taps are the residual stream after each block.
    h = model.stem(x)
    for k, block in enumerate(model.blocks):
        h = block(h)
        assert torch.allclose(tap(z, k, 16), h, atol=1e-6)
        assert torch.allclose(z[:, model.tap_slices[k]], h, atol=1e-6)


def test_config_validation_and_default_corruption():
    with pytest.raises(ValueError):
        SSLConfig(objective='simclr')
    assert SSLConfig(objective='scarf').corruption == 0.6
    assert SSLConfig(objective='vicreg').corruption == 0.3
    assert SSLConfig(objective='vicreg', corruption=0.5).corruption == 0.5


def test_losses_behave():
    torch.manual_seed(0)
    a = torch.randn(64, 8)
    # Identical, decorrelated, unit-variance views: VICReg near its floor, Barlow near 0.
    assert vicreg_loss(a, a) < vicreg_loss(a, torch.randn(64, 8))
    collapsed = torch.zeros(64, 8) + 1e-3 * torch.randn(64, 8)
    assert vicreg_loss(collapsed, collapsed) > vicreg_loss(a, a)
    assert barlow_loss(a, a) < barlow_loss(a, torch.randn(64, 8))


@pytest.mark.parametrize('objective', ['vime', 'vicreg', 'barlow', 'scarf'])
def test_pretrain_improves_validation_loss_and_is_deterministic(objective):
    pool = _pool()
    ssl = SSLConfig(objective=objective, **SMALL)
    cfg = PretrainConfig(steps=60, seed=1, eval_every=20, patience=100, batch=32)
    m0, log0 = pretrain_ssl(pool, ssl, cfg, steps=1)
    m1, log1 = pretrain_ssl(pool, ssl, cfg)
    m2, log2 = pretrain_ssl(pool, ssl, cfg)
    assert log1['val'] <= log0['val'] + 1e-6
    for p, q in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p, q)
    assert log1['parameters'] == sum(p.numel() for p in m1.parameters())


def test_random_objective_is_untrained_seeded_init():
    pool = _pool()
    ssl = SSLConfig(objective='random', **SMALL)
    m, log = pretrain_ssl(pool, ssl, PretrainConfig(seed=3))
    torch.manual_seed(3)
    ref = SSLEncoder(pool.shape[1], ssl)
    for p, q in zip(m.parameters(), ref.parameters()):
        assert torch.equal(p, q)
    assert log['best_step'] == 0 and log['val'] is None


@pytest.mark.parametrize('objective', ['vime', 'vicreg', 'scarf'])
def test_continuation_preserves_ssl_output_and_moves_taps(objective):
    pool = _pool()
    ssl = SSLConfig(objective=objective, **SMALL)
    model, _ = pretrain_ssl(pool, ssl, PretrainConfig(steps=40, seed=0, batch=32, eval_every=20))
    gen = torch.Generator().manual_seed(0)
    rows = preserved_rows(pool[:32], pool, ssl, gen)
    assert rows.shape == (64, 6)
    theta, run = functional_model(model)
    target = run(theta, rows)[0].detach()
    t = theta.clone()
    for _ in range(3):
        t, info = continuation_step(t, lambda v: run(v, rows)[0], target, None, damping=1e-2,
                                    step_size=0.05, cg_steps=50, tolerance=1e-3, generator=gen,
                                    accept='drift')
    with torch.no_grad():
        drift = (run(t, rows)[0] - target).square().mean()
        dz = (run(t, rows)[1] - run(theta, rows)[1]).norm() / run(theta, rows)[1].norm()
    assert float(drift) / 2 <= 1e-3 + 1e-9
    assert (t - theta).norm() > 0 and dz > 0


def test_diagnostics():
    rng = np.random.default_rng(0)
    low = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 10))
    full = rng.normal(size=(200, 10))
    assert effective_rank(low) < 2.5 < effective_rank(full)
    fit, ev = np.arange(100), np.arange(100, 200)
    assert affine_r2(low @ rng.normal(size=(10, 4)) + 3, low, fit, ev) > 0.999
    assert affine_r2(full, low, fit, ev) < 0.2
    torch.manual_seed(0)
    for objective, width_out in (('vime', 12), ('vicreg', 4)):
        model = SSLEncoder(6, SSLConfig(objective=objective, **SMALL))
        theta, run = functional_model(model)
        r = decoder_jacobian_rank(model, theta, run, torch.randn(10, 6), rows=10)
        assert r['jacobian_max_rank'] == min(width_out, 16)
        assert 0 < r['jacobian_rank'] <= r['jacobian_max_rank']


def test_driver_feature_sets():
    taps = [np.ones((3, 2)) * k for k in range(4)]
    sets = driver.feature_sets(taps)
    assert list(sets) == ['tap1', 'tap2', 'tap3', 'tap4', 'all']
    assert sets['all'][0].shape == (3, 8)


def test_pretraining_g3_additions_are_backward_compatible():
    assert ENCODER_SIZES['base'] == dict(width=256, depth=2, embedding=16)
    assert PretrainConfig().max_seconds == 0.0
    pool = _pool()
    cfg = PretrainConfig(steps=30, width=8, embedding=3, seed=0, eval_every=10)
    m1, log1 = pretrain_strong(pool, cfg)
    assert not log1['stopped_at_budget'] and log1['last_step'] == 30
    m2, log2 = pretrain_strong(pool, cfg, steps=100000, max_seconds=0.2, patience=10 ** 6)
    assert log2['stopped_at_budget'] and log2['last_step'] < 100000


def test_driver_tap_split_and_walk_member():
    z = np.arange(24).reshape(2, 12)
    parts = driver.tap_split(z, 4)
    assert len(parts) == 3 and np.array_equal(np.concatenate(parts, axis=1), z)
    pool = _pool()
    ssl = SSLConfig(objective='vicreg', **SMALL)
    model, _ = pretrain_ssl(pool, ssl, PretrainConfig(steps=20, seed=0, batch=32))
    theta, run = functional_model(model)
    rows = preserved_rows(pool[:32], pool, ssl, torch.Generator().manual_seed(0))
    target = run(theta, rows)[0].detach()
    cfg = dict(driver.STAGE2, steps=3, cg_steps=20)
    t, steps = driver.walk_member(run, theta, rows, target, None, torch.Generator().manual_seed(1),
                                  cfg, tolerance=1e-3)
    assert len(steps) == 3 and all(s['accepted'] for s in steps)
    assert all(s['cg_relative_residual'] is not None for s in steps)
