"""Tests for the F4 synthesis tables: they must reproduce numbers quoted in the round 1 reports."""
import math
from pathlib import Path

import pytest

from hnc_repr.experiments.synthesis import Results, build, fmt, from_bounds, t_interval

RESULTS = Path(__file__).resolve().parents[1] / 'results'


@pytest.fixture(scope='module')
def R():
    return Results(RESULTS)


def test_helpers():
    m, h = t_interval([1.0, 2.0, 3.0])
    assert m == 2 and h > 0
    assert math.isnan(t_interval([1.0])[1])
    assert from_bounds([0.1, 0.0, 0.4, 5]) == (0.1, 0.2)
    assert fmt((0.037, 0.015)) == '**+3.7 ± 1.5**'
    assert fmt((0.001, 0.015)) == '+0.1 ± 1.5'
    assert fmt(None) == 'n/a'


def test_e1_matches_report(R):
    # E1 REPORT: synthetic residual, 4 members, full labels, bank minus anchor +8.3 [+7.1, +9.5]
    m, h = R.e1('synthetic', 'HNC bank - anchor', 'residual', 4, 'full')
    assert round(m * 100, 1) == 8.3 and round(h * 100, 1) == 1.2
    assert R.e1('breast-cancer', 'HNC bank - anchor', 'residual', 4, '128') is None


def test_e2_paired_matches_report(R):
    # E2 REPORT: residual minus duplicate anchor, synthetic, 4 members, full, 10 steps: +3.71 ± 1.48
    m, h = R.e2_paired(('10 steps', 'residual', 'step_size=0.2,tolerance=0.01'),
                       ('10 steps', 'duplicate', 'default'), 'synthetic', 4, 'full')
    assert round(m * 100, 2) == 3.71 and round(h * 100, 2) == 1.48
    row = R.e2_row('40 steps', 'synthetic', 'logdet', 'step_size=0.2,tolerance=0.01', 4)
    assert round(row['gain_vs_anchor_full'][0] * 100, 1) == 6.7


def test_e4_and_e5_match_reports(R):
    # E4 REPORT: synthetic CG 50 minus CG 12 held-out drift +2.0e-5
    m, _ = R.e4_paired(('raw_cg50', 'residual|fixed=0.001'), ('raw_w64', 'residual|fixed=0.001'),
                       'synthetic', 'heldout_teacher_mse')
    assert round(m, 6) == 2.0e-5
    # E5 REPORT: pseudo-task minus residual, synthetic, main tol 1e-3, 4 members, full: -0.0157
    m, _ = R.e5('main', 'synthetic', 'pseudotask/tol0.001/m4 - residual : probe_full')
    assert round(m, 4) == -0.0157


def test_build_writes_every_table():
    text = build(RESULTS)
    for heading in ('T0.', 'T1.', 'T2.', 'T3.', 'T4.', 'T5.', 'T6.', 'T7.', 'T8.'):
        assert f'## {heading}' in text
    assert 'nan' not in text
