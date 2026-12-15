from hnc_repr.experiments.solver_bench import job, settings, label
from hnc_repr.experiments.solver_report import interval


def test_settings_grid_and_labels():
    grid = settings((1e-3,), (1e-2,))
    assert [label(s) for s in grid] == ['fixed=0.001', 'relative=0.01',
                                        'fixed=0.001+jacobi', 'relative=0.01+jacobi']


def test_bench_job_smoke():
    args = dict(objectives=['residual'], fixed=[1e-3], relative=[1e-2], members=1, steps=2,
                pretrain_steps=5, embedding=4, steering_size=32, cg_steps=3, step_size=.05,
                tolerance=1e-3, corruption=.3, power_iterations=2, no_independent=True,
                keep_steps=False)
    rec = job(args, 'breast-cancer', 0, 8)
    assert len(rec['runs']) == 4
    s = rec['runs']['residual|relative=0.01']['summary']
    assert 0 <= s['accepted_rate'] <= 1 and s['top_eigenvalue'] > 0
    assert s['solver_time'] > 0 and s['cg_iterations'] <= 3


def test_interval():
    m, h = interval([1., 2., 3.])
    assert m == 2 and h > 0
    assert interval([1., 1.]) == (1., 0.)
