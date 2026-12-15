import json
import numpy as np
import torch
from hnc_repr.baselines import perturb_restore_step, diversity_distill
from hnc_repr.objectives import linear_cka
from hnc_repr.tabular import pretrain, functional_model
from hnc_repr.experiments import h2_pareto


def _setup():
    pool = torch.randn(64, 5, generator=torch.Generator().manual_seed(0))
    model = pretrain(pool, 8, 4, 20, 0, .3)
    theta, run = functional_model(model)
    x = pool[:16]
    target = run(theta, x)[0].detach()
    return pool, model, theta, run, x, target


def test_perturb_restore_respects_tolerance_and_moves():
    pool, _, theta, run, x, target = _setup()
    gen = torch.Generator().manual_seed(1)
    t, info = perturb_restore_step(theta, lambda v: run(v, x)[0], target, step_size=.05,
                                   tolerance=1e-3, generator=gen)
    assert info['accepted']
    drift = float((run(t, x)[0] - target).square().mean() / 2)
    assert drift <= 1e-3 and abs(drift - info['drift']) < 1e-9
    assert (t - theta).norm() > 0


def test_perturb_restore_rejects_impossible_tolerance():
    pool, _, theta, run, x, target = _setup()
    t, info = perturb_restore_step(theta, lambda v: run(v, x)[0] + 1.0, target, step_size=.05,
                                   tolerance=1e-6, min_step=1e-2, generator=torch.Generator().manual_seed(1))
    assert not info['accepted']
    torch.testing.assert_close(t, theta)


def test_diversity_penalty_lowers_cka():
    pool, model, theta, run, x, _ = _setup()
    teacher = lambda v: model(v)  # noqa: E731
    with torch.no_grad():
        existing = [model(x)[1]]
    plain, log0 = diversity_distill(teacher, pool, existing, x, width=8, embedding=4, steps=150,
                                    diversity=0.0, seed=3)
    diverse, log1 = diversity_distill(teacher, pool, existing, x, width=8, embedding=4, steps=150,
                                      diversity=5.0, seed=3)
    assert log1['mean_cka_to_existing'] < log0['mean_cka_to_existing']
    assert log0['wall_time'] > 0 and np.isfinite(log0['distill_loss'])
    with torch.no_grad():
        assert float(linear_cka(diverse(x)[1], existing[0])) == log1['mean_cka_to_existing']


def test_probe_splits_cover_classes_and_are_disjoint():
    y = np.array([0]*30 + [1]*10)
    for train, test, small in h2_pareto.probe_splits(y, 0, 3, 8):
        assert not set(train) & set(test)
        assert set(small) <= set(train) and len(small) == 8
        assert set(y[small]) == {0, 1} and set(y[test]) == {0, 1}


def test_pareto_front():
    pts = [(1e-4, .01), (1e-3, .005), (1e-3, .02), (1e-2, .03), (1e-5, -.01)]
    assert h2_pareto.pareto_front(pts) == [(1e-5, -.01), (1e-4, .01), (1e-3, .02), (1e-2, .03)]


def test_driver_unit_and_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(h2_pareto, 'TOLERANCES', (1e-4, 1e-3, 1e-2))
    monkeypatch.setattr(h2_pareto, 'STEP_SIZES', (.1, .1, .1))
    cfg = dict(h2_pareto.DEFAULTS, members=2, steps=2, pretrain_steps=20, repeats=2, width=8, embedding=4)
    for method in ('residual', 'cka', 'independent'):
        for seed in (0, 1):
            h2_pareto.run_unit(('breast-cancer', seed, method, cfg, str(tmp_path), True))
    unit = json.loads((tmp_path / 'raw' / 'breast-cancer_s0_residual.json').read_text())
    member = unit['records'][0]['members'][0]
    for key in ('heldout_teacher_mse', 'novelty_in_sample', 'novelty_out_of_sample', 'cka_to_anchor',
                'relative_weight_distance', 'heldout_mask_accuracy', 'wall_time'):
        assert key in member
    summary, comparisons = h2_pareto.analyze(tmp_path)
    assert any(s['method'] == 'residual' and s['seeds'] == 2 for s in summary)
    assert any(k.startswith('residual-cka|breast-cancer|k=2') for k in comparisons)
    assert (tmp_path / 'pareto_full.png').exists()
