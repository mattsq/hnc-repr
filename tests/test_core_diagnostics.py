import torch
from hnc_repr.core import (cg, soft_project, continuation_step, top_eigenvalue,
                           gauss_newton_diagonal)

A = torch.tensor([[2., 0., 1.], [0., 1., 0.]], dtype=torch.float64)
G = A.T @ A / 2


def test_cg_reports_iterations_and_residual():
    M = torch.tensor([[4., 1.], [1., 3.]], dtype=torch.float64)
    b = torch.tensor([1., 2.], dtype=torch.float64)
    info = {}
    x = cg(lambda v: M @ v, b, iterations=10, info=info)
    torch.testing.assert_close(x, torch.linalg.solve(M, b))
    assert 1 <= info['cg_iterations'] <= 2 and info['cg_relative_residual'] < 1e-5


def test_preconditioned_projection_matches_exact_solve():
    t = torch.zeros(3, dtype=A.dtype); g = torch.tensor([1., 2., 3.], dtype=A.dtype)
    info = {}
    d = soft_project(lambda t: A @ t, t, g, 0.1, preconditioner=torch.diagonal(G), info=info)
    expected = torch.linalg.solve(torch.eye(3, dtype=A.dtype) + G / .1, g)
    torch.testing.assert_close(d, expected)
    assert info['cg_iterations'] <= 3 and info['time_cg'] >= 0 and info['time_jvp'] >= 0


def test_top_eigenvalue_and_diagonal():
    t = torch.zeros(3, dtype=A.dtype)
    gen = torch.Generator().manual_seed(0)
    lam, vec = top_eigenvalue(lambda t: A @ t, t, iterations=50, generator=gen)
    assert abs(lam - torch.linalg.eigvalsh(G).max().item()) < 1e-8
    diag = gauss_newton_diagonal(lambda t: A @ t, t, probes=4000, generator=gen)
    torch.testing.assert_close(diag, torch.diagonal(G), atol=0.05, rtol=0.05)


def test_defaults_unchanged_and_diagnostics_reported():
    t = torch.zeros(3); target = torch.zeros(1)
    out = lambda v: v[:1]; obj = lambda v: v[1]
    a = continuation_step(t, out, target, obj, step_size=.1)
    b = continuation_step(t, out, target, obj, step_size=.1, diagnostics=False)
    assert torch.equal(a[0], b[0]) and a[1] == b[1]
    assert set(a[1]) == {'accepted', 'drift', 'step_size', 'objective'}
    state = {}
    new, info = continuation_step(t, out, target, obj, step_size=.1, relative_damping=1e-2,
                                  precondition='jacobi', state=state,
                                  generator=torch.Generator().manual_seed(0))
    assert info['accepted'] and new[1] > 0 and abs(new[0]) < 1e-3
    assert abs(info['top_eigenvalue'] - 1.0) < 1e-6
    assert abs(info['damping'] - 1e-2) < 1e-8 and 'eigenvector' in state
    for key in ('cg_iterations', 'cg_relative_residual', 'restore_iterations', 'backtracks',
                'wall_time', 'time_restore', 'time_power', 'time_preconditioner'):
        assert key in info


def test_diagnostics_fixed_damping_close_to_legacy():
    torch.manual_seed(0)
    W = torch.randn(5, 8)
    out = lambda v: torch.tanh(W @ v); t = torch.randn(8) * .1; target = out(t).detach()
    obj = lambda v: v.sum()
    a, ia = continuation_step(t, out, target, obj, step_size=.05)
    b, ib = continuation_step(t, out, target, obj, step_size=.05, diagnostics=True)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    assert ia['accepted'] == ib['accepted'] and ib['restore_iterations'] > 0
