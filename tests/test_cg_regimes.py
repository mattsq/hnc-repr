import numpy as np
from hnc_repr.experiments import cg_regimes as cr


def test_configs_prune_long_runs_for_extra_cg_budgets():
    assert {c['steps'] for c in cr.configs(50)} == {10, 40}
    assert {c['steps'] for c in cr.configs(25)} == {10}
    assert len(cr.configs(12)) == 2 * 3 * 3


def test_upper_front_is_monotone_and_interpolates():
    front = cr.upper_front([(0., 1.), (-1., 2.), (1., 0.5), (2., 3.)])
    assert list(front[1]) == [2., 2., 2., 3.]
    assert cr.front_value(front, 1.5) == 2.5
    assert cr.front_value(front, 5.) is None


def _row(seed, cg, drift, nov, gain):
    return dict(dataset='d', objective='residual', k=4, seed=seed, cg=cg, steps=10, step_size=.1,
                tolerance=1e-3, heldout_teacher_mse=drift, novelty_out_of_sample=nov,
                novelty_in_sample=nov * 1.5, gain_full=gain, gain_l64=gain, full_steps=10.,
                accepted_steps=10., mean_accepted_step=.1, cg_relative_residual_steered=.5,
                projected_cosine=.9, backtracks=0.)


def test_regime_map_labels_paired_direction():
    rows = [_row(s, 12, 1e-3, 1e-3, .01) for s in range(3)]
    rows += [_row(s, 50, 2e-3, 3e-3, .02) for s in range(3)]
    (e,) = cr.regime_map(rows)
    assert e['regime'] == 'E4-like (both rise)'
    assert np.isclose(np.exp(e['log_ratio_novelty_per_drift'][0]), 1.5)
    assert np.isclose(e['diff_gain_full'][0], .01)


def test_matched_drift_compares_inside_shared_range():
    rows = []
    for s in range(3):
        for drift, gain in ((1e-4, 0.), (1e-2, .02)):
            rows.append(_row(s, 12, drift, 1e-3, gain))
            rows.append(_row(s, 50, drift, 1e-3, gain + .01))
    out = cr.matched_drift(rows, 'gain_full', grid=[-5., -3., -1.])
    assert [e['log10_drift'] for e in out] == [-3.]
    assert np.isclose(out[0]['diff'][0], .01) and out[0]['seeds'] == 3
