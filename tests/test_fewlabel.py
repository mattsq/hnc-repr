import numpy as np
import pytest
import torch

from hnc_repr.core import continuation_step
from hnc_repr.fewlabel import (class_covering_subset, finetune, finetuned_score, label_targets,
                               loo_ridge_score, mlp_probe)
from hnc_repr.ssl_anchors import SSLConfig, SSLEncoder, preserved_rows
from hnc_repr.tabular import functional_model
from hnc_repr.experiments import fewlabel_steering as driver

SMALL = dict(width=16, blocks=2)


def _encoder(columns=6, seed=0):
    torch.manual_seed(seed)
    return SSLEncoder(columns, SSLConfig(objective='vime', **SMALL)).eval()


def test_loo_ridge_matches_explicit_leave_one_out():
    from sklearn.linear_model import Ridge
    g = torch.Generator().manual_seed(0)
    z = torch.randn(20, 5, generator=g, dtype=torch.float64)
    y = z[:, 0] * 2 + 0.3 * torch.randn(20, generator=g, dtype=torch.float64)
    t = (y - y.mean())[:, None]
    score = float(loo_ridge_score(z, t, ridge=0.5))
    # Reference: explicit LOO with the same standardisation and penalty, no intercept (kernel is
    # built from z standardised over all rows, as in the function).
    zs = ((z - z.mean(0)) / z.std(0)).numpy()
    lam = 0.5 * np.mean(np.sum(zs ** 2, axis=1))
    preds = []
    for i in range(20):
        keep = np.arange(20) != i
        m = Ridge(alpha=lam, fit_intercept=False).fit(zs[keep], t.numpy()[keep, 0])
        preds.append(m.predict(zs[i:i + 1])[0])
    ref = 1 - np.sum((t.numpy()[:, 0] - preds) ** 2) / np.sum(t.numpy() ** 2)
    assert score == pytest.approx(ref, abs=1e-6)


def test_loo_ridge_is_differentiable_and_ranks_informative_features():
    g = torch.Generator().manual_seed(1)
    y = torch.randn(32, generator=g)
    t = label_targets(y.numpy(), False)
    good = torch.cat([y[:, None], torch.randn(32, 3, generator=g)], 1).requires_grad_()
    bad = torch.randn(32, 4, generator=g)
    s = loo_ridge_score(good, t)
    s.backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()
    assert float(s) > float(loo_ridge_score(bad, t)) + 0.5


def test_label_targets_shapes():
    t = label_targets(np.array([0, 1, 2, 1]), True)
    assert t.shape == (4, 3) and torch.allclose(t.sum(0), torch.zeros(3), atol=1e-6)
    r = label_targets(np.array([1.0, 2.0, 3.0]), False)
    assert r.shape == (3, 1) and abs(float(r.mean())) < 1e-6


def test_class_covering_subset():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 30)
    idx = class_covering_subset(y, 16, rng, True)
    assert len(idx) == 16 and len(set(idx)) == 16 and set(y[idx]) == set(range(10))
    idx = class_covering_subset(y, 32, np.random.default_rng(1), True)
    assert np.bincount(y[idx], minlength=10).min() >= 2
    idx = class_covering_subset(np.arange(50.0), 8, rng, False)
    assert len(idx) == 8
    with pytest.raises(ValueError):
        class_covering_subset(y, 5, rng, True)


@pytest.mark.parametrize('classification', [True, False])
def test_finetune_learns_and_distillation_preserves(classification):
    torch.manual_seed(0)
    x = torch.randn(64, 6)
    y = (x[:, 0] > 0).long().numpy() if classification else (2 * x[:, 0]).numpy()
    enc = _encoder()
    last = slice(16, 32)
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    free = finetune(enc, x, y, classification, tap=last, steps=60, lr=3e-3)
    kept = finetune(enc, x, y, classification, tap=last, steps=60, lr=3e-3, distill_rows=x,
                    distill_weight=100.0)
    for k, v in enc.state_dict().items():           # the anchor is not modified
        assert torch.equal(v, before[k])
    score = finetuned_score(free, x, y, classification)
    assert score > (0.8 if classification else 0.5)
    with torch.no_grad():
        base = enc(x)[0]
        d_free = (free.encoder(x)[0] - base).square().mean()
        d_kept = (kept.encoder(x)[0] - base).square().mean()
    assert d_kept < d_free


@pytest.mark.parametrize('classification', [True, False])
def test_mlp_probe_runs(classification):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 4))
    y = (x[:, 0] > 0).astype(int) if classification else x[:, 0] * 2
    s = mlp_probe(x[:40], x[40:], y[:40], y[40:], classification, max_iter=300)
    assert s > (0.7 if classification else 0.5)


def test_readout_steering_raises_loo_and_preserves_outputs():
    torch.manual_seed(0)
    pool = torch.randn(200, 6)
    enc = _encoder()
    t0, run = functional_model(enc)
    gen = torch.Generator().manual_seed(0)
    rows = preserved_rows(pool[:64], pool, enc.cfg, gen)
    with torch.no_grad():
        teacher = run(t0, rows)[0]
    xl = pool[100:132]
    t_lab = label_targets(torch.tanh(pool[100:132, 2] * pool[100:132, 3]).numpy(), False)
    last = slice(16, 32)
    objective = lambda th: loo_ridge_score(run(th, xl)[1][:, last], t_lab)  # noqa: E731
    th = t0
    for _ in range(3):
        th, info = continuation_step(th, lambda v: run(v, rows)[0], teacher, objective, damping=1e-2,
                                     step_size=0.2, cg_steps=30, tolerance=1e-3, generator=gen,
                                     accept='drift')
    assert float(objective(th)) > float(objective(t0))
    with torch.no_grad():
        assert float((run(th, rows)[0] - teacher).square().mean() / 2) <= 1e-3


def test_probe_splits_disjoint_and_nested_in_train():
    y = np.repeat(np.arange(3), 40)
    splits = driver.probe_splits(y, 0, [16, 32], 2, True)
    assert len(splits) == 2
    for test, labelled in splits:
        for b, lab in labelled.items():
            assert len(lab) == b
            assert not set(lab) & set(test)


def test_analyze_on_fake_units(tmp_path):
    methods = driver.METHODS
    rng = np.random.default_rng(0)
    for table in ('adult', 'abalone'):
        for seed in (0, 1):
            for budget in (16, 64):
                diag = {m: dict(output_mse_rel=0.01, recon_mse=1.0, mask_bce=0.5) for m in driver.PRESERVED}
                for m in driver.PRESERVED:
                    if m.startswith('steer') or m == 'random_walk':
                        diag[m]['loo_labelled'] = 0.5
                    if m.startswith('steer'):
                        diag[m]['affine_r2_last'] = 0.99
                diag['loo_anchor'] = 0.3
                res = [dict(scores={m: float(rng.uniform()) for m in methods if m != 'independent_matched'},
                            diag=diag, times=dict(steer=10.0, random_walk=10.0, finetune=1.0,
                                                  finetune_distill=2.0, mlp=3.0)) for _ in range(2)]
                u = dict(table=table, seed=seed, budget=budget, walk=dict(steps=20), pretrain_time=5.0,
                         independent_time=[5.0, 5.0, 5.0], anchor_preservation=dict(recon_mse=1.0, mask_bce=0.5),
                         resplits=res)
                p = tmp_path / 'raw' / f'{table}_s{seed}_l{budget}.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                import json
                p.write_text(json.dumps(u))
    summary = driver.analyze(tmp_path)
    assert 'steer10' in summary['diffs']
    assert summary['cost']['adult']['matched_k'] == 1.0
    assert (tmp_path / 'tables.md').exists()


def test_holdout_readout():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(60, 4))
    y = z[:, 0] * 3
    assert driver.holdout_readout(z[:30], z[30:], y[:30], y[30:], False, ridge=1e-3) > 0.95
    yc = (z[:, 1] > 0).astype(int)
    assert driver.holdout_readout(z[:30], z[30:], yc[:30], yc[30:], True, ridge=1e-3) > 0.8
    noise = rng.normal(size=(60, 4))
    assert driver.holdout_readout(noise[:30], noise[30:], y[:30], y[30:], False) < 0.3
