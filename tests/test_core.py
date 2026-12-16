import torch
from hnc_repr.core import soft_project, continuation_step
from hnc_repr.objectives import linear_cka, residual_novelty


def test_projection_matches_exact_solve():
    A=torch.tensor([[2.,0.,1.],[0.,1.,0.]],dtype=torch.float64)
    t=torch.zeros(3,dtype=A.dtype); g=torch.tensor([1.,2.,3.],dtype=A.dtype)
    d=soft_project(lambda t:A@t,t,g,0.1)
    expected=torch.linalg.solve(torch.eye(3,dtype=A.dtype)+A.T@A/(2*.1),g)
    torch.testing.assert_close(d,expected)


def test_null_direction():
    t=torch.zeros(3); target=torch.zeros(1)
    new,info=continuation_step(t,lambda v:v[:1],target,lambda v:v[1],step_size=.1)
    assert info['accepted'] and new[1]>0 and new[0]==0


def test_novelty():
    e=torch.randn(200,4); z=e@torch.randn(4,4)
    assert residual_novelty(z,e)<.001
    assert residual_novelty(torch.randn_like(z),e)>.8
    torch.testing.assert_close(linear_cka(e,e),torch.tensor(1.))


def test_accept_drift_allows_objective_decrease():
    # Output ignores v[1:], so the step lies in the null space. The objective
    # peaks at v[1] = 1; a full 0.5 step from 0.99 overshoots and lowers it.
    t = torch.tensor([0., .99, 0.], dtype=torch.float64)
    output = lambda v: v[:1]
    target = output(t).detach()
    objective = lambda v: -(v[1] - 1.0) ** 2
    kw = dict(step_size=.5, cg_steps=5, tolerance=1e-8)
    _, strict = continuation_step(t, output, target, objective, diagnostics=True, **kw)
    _, loose = continuation_step(t, output, target, objective, accept='drift', **kw)
    assert strict['accepted'] and strict['step_size'] < .5 and not strict['objective_decreased']
    assert loose['accepted'] and loose['step_size'] == .5 and loose['objective_decreased']


def test_accept_rejects_unknown_rule():
    import pytest
    with pytest.raises(ValueError):
        continuation_step(torch.zeros(3), lambda v: v[:1], torch.zeros(1), None, accept='bogus')
