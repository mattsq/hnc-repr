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
