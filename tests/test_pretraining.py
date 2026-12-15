import json

import numpy as np
import pytest
import torch

from hnc_repr.pretraining import (DeepTabularEncoder, PretrainConfig, _lr_lambda, make_encoder,
                                  mask_pos_weight, pretrain_strong, ssl_metrics, ssl_split)
from hnc_repr.tabular import TabularEncoder, functional_model
from hnc_repr.experiments import strong_anchor as sa


def _pool(n=200, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 2, generator=g)
    return torch.cat([base, base @ torch.randn(2, d - 2, generator=g)], dim=1)


@pytest.mark.parametrize('depth,heads', [(2, 'linear'), (2, 'mlp'), (3, 'linear'), (1, 'mlp')])
def test_make_encoder_is_functional_model_compatible(depth, heads):
    torch.manual_seed(0)
    model = make_encoder(7, 16, 4, depth, heads)
    assert isinstance(model, TabularEncoder)
    assert isinstance(model, DeepTabularEncoder) == (depth != 2)
    x = torch.randn(5, 7)
    out, z = model(x)
    assert out.shape == (5, 14) and z.shape == (5, 4)
    theta, run = functional_model(model)
    out2, z2 = run(theta, x)
    assert torch.allclose(out, out2) and torch.allclose(z, z2)


def test_make_encoder_rejects_bad_options():
    with pytest.raises(ValueError):
        make_encoder(3, 4, 2, 0)
    with pytest.raises(ValueError):
        make_encoder(3, 4, 2, 2, 'deep')


def test_ssl_split_is_disjoint_and_seeded():
    tr, va = ssl_split(100, 0.15, 3)
    assert len(va) == 15 and len(tr) == 85
    assert not set(tr) & set(va) and set(tr) | set(va) == set(range(100))
    tr2, va2 = ssl_split(100, 0.15, 3)
    assert (va == va2).all()
    assert not (ssl_split(100, 0.15, 4)[1] == va).all()
    # Tiny pools keep every row for training and switch validation off.
    tr, va = ssl_split(10, 0.15, 0)
    assert len(tr) == 10 and len(va) == 0
    assert len(ssl_split(20, 0.15, 0)[1]) == 8


def test_lr_schedule_warms_up_then_decays_to_floor():
    cfg = PretrainConfig(steps=100, lr=1e-3, final_lr=1e-5, warmup=0.1)
    f = _lr_lambda(cfg)
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(100) == pytest.approx(0.01)
    assert all(f(s) >= f(s + 1) - 1e-12 for s in range(10, 100))


def test_mask_pos_weight():
    assert mask_pos_weight(0.3, False) is None
    assert float(mask_pos_weight(0.3, True)) == pytest.approx(0.7 / 0.3)


def test_ssl_metrics_majority_and_auroc():
    class Oracle(torch.nn.Module):
        def forward(self, x):
            # Reconstruction is perfect for the clean target x=0, mask logits from the input.
            return torch.cat([torch.zeros_like(x), x * 10 - 5], dim=1), x
    mask = torch.rand(400, 3, generator=torch.Generator().manual_seed(0)) < 0.3
    x = torch.zeros(400, 3)
    m = ssl_metrics(Oracle(), x, mask.float(), mask)
    assert m['mask_auroc'] == pytest.approx(1.0)
    assert m['mask_accuracy'] == pytest.approx(1.0)
    assert m['mask_majority'] == pytest.approx(1 - mask.float().mean().item())
    assert m['reconstruction_mse'] == pytest.approx(0.0)


def test_pretrain_strong_is_deterministic_and_restores_best():
    pool = _pool()
    kw = dict(steps=120, width=16, embedding=4, eval_every=10, patience=50, seed=1)
    a, log_a = pretrain_strong(pool, **kw)
    b, log_b = pretrain_strong(pool, PretrainConfig(**kw))
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)
    assert log_a['best_step'] == log_b['best_step']
    best = min(h['loss'] for h in log_a['history'])
    assert log_a['val']['loss'] == pytest.approx(best, rel=1e-5)
    assert log_a['ssl_val_rows'] == 30 and log_a['ssl_train_rows'] == 170
    assert not a.training
    json.dumps(log_a)


def test_pretrain_strong_stops_early_and_handles_balanced_heads():
    pool = _pool(60)
    model, log = pretrain_strong(pool, steps=5000, width=8, embedding=2, eval_every=5, patience=2,
                                 min_delta=0.5, balanced_mask=True, heads='mlp', seed=0)
    assert log['stopped_early'] and log['last_step'] < 5000
    assert log['best_step'] <= log['last_step']
    assert isinstance(model.mask, torch.nn.Sequential)


def test_pretrain_strong_without_validation_rows():
    model, log = pretrain_strong(_pool(12), steps=20, width=8, embedding=2)
    assert log['val'] is None and log['best_step'] == 20 and log['ssl_val_rows'] == 0


# ---------------------------------------------------------------- experiment helpers

def test_grid_and_recipe_keys():
    configs = sa.grid_configs()
    assert len(configs) == 24
    assert len({sa.recipe_key(c) for c in configs}) == 24
    assert sa.size_class(569) == 'small' and sa.size_class(1797) == 'large'


def test_tuned_ridge_and_regression_splits():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    y = x @ np.array([1., -2., 0., .5, 0.]) + 0.1 * rng.normal(size=200)
    out = sa.tuned_ridge([x[:100]], [x[100:]], y[:100], y[100:])
    assert out['r2'] > 0.95 and out['alpha'] in sa.ALPHAS
    for tr, te, sub in sa.regression_splits(50, 0, 3, 16):
        assert not set(tr) & set(te) and set(sub) <= set(tr) and len(sub) == 16


def test_select_recipes_uses_ssl_validation_only(tmp_path):
    raw = tmp_path / 'stage1' / 'raw'
    raw.mkdir(parents=True)
    for seed in range(2):
        recipes = {}
        for i, cfg in enumerate(sa.grid_configs()[:3]):
            # Recipe 2 has the best validation reconstruction but the worst probe.
            recon = [0.5, 0.4, 0.1][i]
            recipes[sa.recipe_key(cfg)] = dict(config=cfg, log=dict(val=dict(reconstruction_mse=recon)),
                                               probe=dict(full=[0.9, 0.8, 0.1][i]))
        (raw / f't_s{seed}.json').write_text(json.dumps(dict(table='t', seed=seed, size_class='small',
                                                             recipes=recipes)))
    chosen = sa.select_recipes(tmp_path)
    assert chosen['small']['recipe'] == sa.recipe_key(sa.grid_configs()[2])
    assert (tmp_path / 'stage1' / 'selection.json').exists()


def test_stage2_unit_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, 'STAGE2', dict(sa.STAGE2, members=2, steps=2, cg_steps=4))
    recipe = dict(config=dict(steps=30, width=8, heads='linear', balanced_mask=False))
    path = sa.stage2_unit(('wine', 0, {'small': recipe, 'large': recipe}, tmp_path))
    out = json.loads(open(path).read())
    expected = {'anchor', 'raw', 'raw+anchor', 'duplicate_2', 'independent_2', 'wide_2',
                'residual_2', 'logdet_2'}
    assert set(out['scores']) == expected
    for name in ('residual', 'logdet'):
        logs = out['members'][name]
        assert len(logs) == 2
        assert all(0 <= lg['novelty_out_of_sample'] <= 1.0 + 1e-6 for lg in logs)
        assert all(lg['heldout_teacher_mse'] >= 0 for lg in logs)
    assert len(out['times']['independent']) == 2
    summary, text = sa.analyze_stage2(tmp_path)
    assert summary['rows'] and 'wine' in text


def test_tuned_ridge_clip_limits_extrapolation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 3))
    y = x[:, 0] + 0.1 * rng.normal(size=100)
    test = rng.normal(size=(20, 3))
    test[0, 0] = 1e3                      # one wildly out-of-range row
    yt = np.clip(test[:, 0], -3, 3)
    clipped = sa.tuned_ridge([x], [test], y, yt, clip=True)['r2']
    unclipped = sa.tuned_ridge([x], [test], y, yt)['r2']
    assert clipped > 0.5 > unclipped
