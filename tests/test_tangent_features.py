import numpy as np
import torch
from torch import nn

from hnc_repr.latent_factors import flat
from hnc_repr.tangent_features import (Sensitivity, gradient_direction, lowrank_direction,
                                       random_direction, tangent_features, unit)


class Tiny(nn.Module):
    def __init__(self, columns=5, width=8, rep=3, outputs=2):
        super().__init__()
        self.a = nn.Linear(columns, width)
        self.b = nn.Linear(width, rep)
        self.head = nn.Linear(rep, outputs)

    def forward(self, x, return_taps=False):
        z = self.b(torch.tanh(self.a(x)))
        return self.head(z), z


def _setup(rows=6, seed=0):
    torch.manual_seed(seed)
    m = Tiny()
    theta, run = flat(m)
    x = torch.randn(rows, 5)
    return m, theta, run, x, (lambda t: run(t, x)[0])


def test_kernel_and_param_modes_agree():
    _, theta, run, x, output = _setup()
    k = Sensitivity(output, theta, 'kernel')
    p = Sensitivity(output, theta, 'param')
    n = min(len(k.lam), 12)
    assert torch.allclose(k.lam[:n], p.lam[:n], rtol=1e-4, atol=1e-6)
    v = random_direction(theta, torch.Generator().manual_seed(1))
    for c in (1e-2, 1e-6):
        sk, rk = k.split(v, c)
        sp, rp = p.split(v, c)
        assert torch.allclose(sk, sp, atol=1e-4)
        assert torch.allclose(sk + rk, v, atol=1e-6)


def test_null_part_is_invisible_to_source():
    _, theta, run, x, output = _setup()
    s = Sensitivity(output, theta, 'kernel')
    v = random_direction(theta, torch.Generator().manual_seed(2))
    sens, rest = s.split(v, 0.0)          # all output-visible directions removed
    assert s.jv(rest).abs().max() < 1e-4 * s.jv(v).abs().max()
    assert torch.allclose(s.jv(sens), s.jv(v), atol=1e-4)
    # Sensitive part is orthogonal to the rest.
    assert abs(float(sens @ rest)) < 1e-4 * float(v @ v)


def test_tangent_features_match_finite_difference():
    _, theta, run, x, _ = _setup()
    rep = lambda t, xx: run(t, xx)[1]  # noqa: E731
    v = random_direction(theta, torch.Generator().manual_seed(3))
    f = tangent_features(rep, theta, [v, 2 * v], x, chunk=4)
    eps = 1e-3
    fd = (rep(theta + eps * v, x) - rep(theta - eps * v, x)) / (2 * eps)
    assert f.shape == (6, 6)
    assert torch.allclose(f[:, :3], fd, atol=1e-3)
    assert torch.allclose(f[:, 3:], 2 * f[:, :3], atol=1e-5)


def test_lowrank_direction_structure():
    m, theta, _, _, _ = _setup()
    named = [(n, p.shape) for n, p in m.named_parameters()]
    d = lowrank_direction(named, torch.Generator().manual_seed(0))
    assert d.shape == theta.shape and abs(float(d.norm()) - 1) < 1e-5
    offset = 0
    for name, shape in named:
        k = int(np.prod(shape))
        block = d[offset:offset + k].reshape(shape)
        if name.endswith('weight'):
            assert torch.linalg.matrix_rank(block) == 1
        else:
            assert torch.count_nonzero(block) == 0
        offset += k


def test_gradient_direction_unit_and_ascent():
    _, theta, run, x, _ = _setup()
    obj = lambda t: run(t, x)[1].square().mean()  # noqa: E731
    g = gradient_direction(obj, theta)
    assert abs(float(g.norm()) - 1) < 1e-5
    assert obj(theta + 1e-3 * g) > obj(theta)
    assert abs(float(unit(torch.ones(4)).norm()) - 1) < 1e-6
