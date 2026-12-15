import numpy as np
import torch

from hnc_repr.pretraining import make_encoder
from hnc_repr.tabular import TabularEncoder, corrupt, functional_model
from hnc_repr.walks import (Diagnostics, WalkConfig, affine_r2, decoder_metric, pairwise_similarity,
                            run_walk, split_functional)


def _data(columns=6, n=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, columns, generator=g)
    steer, hold, pool = x[:32], x[32:64], x[64:]
    sc, _ = corrupt(steer, pool, 0.3, g)
    hc, hm = corrupt(hold, pool, 0.3, g)
    return steer, torch.cat([steer, sc]), hold, hc, hm


def test_split_functional_matches_model():
    torch.manual_seed(0)
    for model in (TabularEncoder(6, 16, 4), make_encoder(6, 16, 4, 2, 'mlp')):
        theta, encode, decode = split_functional(model)
        t2, run = functional_model(model)
        assert torch.equal(theta, t2)
        x = torch.randn(5, 6)
        out, z = run(theta, x)
        assert torch.allclose(encode(theta, x), z)
        assert torch.allclose(decode(theta, z), out)


def test_decoder_metric_linear_head_is_head_gram():
    torch.manual_seed(0)
    model = TabularEncoder(6, 16, 4)
    theta, encode, decode = split_functional(model)
    z = encode(theta, torch.randn(7, 6)).detach()
    w = torch.cat([model.reconstruction.weight, model.mask.weight]).detach()
    assert torch.allclose(decoder_metric(decode, theta, z), w.T @ w, atol=1e-5)


def test_affine_r2_and_pairs():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 4))
    assert affine_r2(a @ rng.normal(size=(4, 4)) + 3, a) > 0.999
    assert affine_r2(rng.normal(size=(200, 4)), a) < 0.1
    pairs = pairwise_similarity([a, a * 2, rng.normal(size=(200, 4))])
    assert len(pairs) == 3 and abs(pairs[0]['cka'] - 1) < 1e-5


def test_diagnostics_at_anchor():
    torch.manual_seed(0)
    model = TabularEncoder(6, 16, 4)
    steer, sx, hold, hc, hm = _data()
    diag = Diagnostics(model, split_functional(model)[0], hold, hc, hm)
    d = diag(diag.theta0)
    assert d['heldout_teacher_mse'] == 0 and d['rel_embedding_change'] == 0
    assert abs(d['cka'] - 1) < 1e-5 and d['affine_r2'] > 0.9999
    assert len(d['decoder']['singular_values']) == 4


def test_short_walk_preserves_function_and_checkpoints():
    torch.manual_seed(0)
    model = TabularEncoder(6, 16, 4)
    steer, sx, hold, hc, hm = _data()
    diag = Diagnostics(model, split_functional(model)[0], hold, hc, hm)
    for spec in (dict(objective='residual', accept='drift'),
                 dict(objective='random', relative_damping=1e-2)):
        cfg = WalkConfig(steps=12, checkpoints=(5, 10), probe_at=(10,), cg_steps=20,
                         tolerance=1e-3, step_size=0.05, **spec)
        calls = []
        res = run_walk(model, steer, sx, diag, cfg, probe=lambda t: calls.append(1) or {'full': 0.5})
        steps = [r['step'] for r in res['records']]
        assert steps == [0, 5, 10, 12]
        assert len(calls) == 2  # step 0 and step 10
        assert res['records'][-1]['cumulative_accepted'] > 0
        assert res['records'][-1]['rel_weight_change'] > 0
        # Drift is measured from the anchor teacher, so it stays near tolerance.
        assert res['records'][-1]['heldout_teacher_mse'] < 0.05
    assert res['records'][-1]['top_eigenvalue'] > 0


def test_degradation_stop():
    torch.manual_seed(0)
    model = TabularEncoder(6, 16, 4)
    steer, sx, hold, hc, hm = _data()
    diag = Diagnostics(model, split_functional(model)[0], hold, hc, hm)
    cfg = WalkConfig(steps=20, checkpoints=(2, 4), probe_at=(), cg_steps=5, tolerance=1.0,
                     step_size=1.0, degradation_budget=0.0, objective='random')
    res = run_walk(model, steer, sx, diag, cfg)
    assert res['stop'] == 'degradation' and res['steps_run'] == 2
