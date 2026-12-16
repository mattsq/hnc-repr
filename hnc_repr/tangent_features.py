"""Null-space tangent features: directional derivatives of a representation.

For an anchor with flat parameters ``theta0``, representation ``z_theta(x)``
and preserved source output ``f_theta`` on a fixed set of steering inputs,
a parameter direction ``v`` defines the feature map

    r_v(x) = J_z(x) v = d/d delta  z_{theta0 + delta v}(x) at delta = 0,

the first-order change of the representation along ``v``. If ``v`` lies in
the (approximate) null space of the source Jacobian ``J_f`` (``J_f v ~ 0``),
moving along ``v`` leaves the source output unchanged to first order, so
``r_v`` is a "source-insensitive" derivative feature: a one-step,
infinitesimal version of an HNC member's change of representation.

The source sensitivity is summarised by :class:`Sensitivity`, which holds the
eigendecomposition of the Gauss-Newton geometry in one of two equivalent forms:

* ``'kernel'`` (output space, for models with more parameters than preserved
  outputs): ``K = J_f J_f^T = U diag(lam) U^T``; the right singular vectors
  of ``J_f`` are ``J_f^T u_i / sqrt(lam_i)``.
* ``'param'`` (parameter space, for small models): ``J_f^T J_f = V diag(lam) V^T``.

A cutoff ``c`` keeps the "sensitive" directions with ``lam_i > c * lam_max``;
:meth:`Sensitivity.split` splits a direction into its sensitive (row-space)
part and the remainder (approximate null-space part). Directions are made by
:func:`random_direction`, :func:`lowrank_direction` and :func:`gradient_direction`,
and turned into features by :func:`tangent_features`.
"""
import torch
from torch.func import jvp, vjp, vmap


class Sensitivity:
    """Source-sensitive subspace of ``output`` (a function of flat theta) at ``theta``."""

    def __init__(self, output, theta, mode='kernel', chunk=128):
        if mode not in ('kernel', 'param'):
            raise ValueError("mode must be 'kernel' or 'param'")
        self.output, self.theta, self.mode = output, theta.detach(), mode
        y, self._pullback = vjp(output, self.theta)
        self.shape, m = y.shape, y.numel()
        self.outputs = m
        eye_rows = lambda lo, hi: torch.zeros(hi - lo, m, dtype=y.dtype).index_put_(  # noqa: E731
            (torch.arange(hi - lo), torch.arange(lo, hi)), torch.ones(hi - lo, dtype=y.dtype))
        pull = lambda u: self._pullback(u.reshape(self.shape))[0]  # noqa: E731
        if mode == 'param':
            p = self.theta.numel()
            G = torch.zeros(p, p, dtype=torch.float64)
            for lo in range(0, m, chunk):
                rows = vmap(pull)(eye_rows(lo, min(m, lo + chunk))).detach().double()
                G += rows.T @ rows
            lam, vec = torch.linalg.eigh((G + G.T) / 2)
        else:
            K = torch.zeros(m, m, dtype=torch.float64)
            for lo in range(0, m, chunk):
                hi = min(m, lo + chunk)
                K[lo:hi] = vmap(lambda u: self.jv(pull(u)))(eye_rows(lo, hi)).detach().double()
            lam, vec = torch.linalg.eigh((K + K.T) / 2)
        order = torch.argsort(lam, descending=True)
        self.lam, self.vec = lam[order].clamp_min(0), vec[:, order]

    def jv(self, v):
        """J_f v, flattened."""
        return jvp(self.output, (self.theta,), (v,))[1].reshape(-1)

    def rank_above(self, cutoff):
        """Number of directions with eigenvalue above ``cutoff * lam_max``."""
        return int((self.lam > cutoff * self.lam[0]).sum())

    def split(self, v, cutoff):
        """``(sensitive, rest)``: projection of ``v`` on the top directions and the remainder."""
        r = self.rank_above(cutoff)
        v = v.detach()
        if r == 0:
            return torch.zeros_like(v), v
        if self.mode == 'param':
            V = self.vec[:, :r]
            sens = (V @ (V.T @ v.double())).to(v.dtype)
        else:
            U, lam = self.vec[:, :r], self.lam[:r]
            coef = U @ ((U.T @ self.jv(v).double()) / lam)
            sens = self._pullback(coef.to(v.dtype).reshape(self.shape))[0].detach()
        return sens, v - sens

    def first_order_drift(self, v):
        """Mean squared first-order output change ``|J_f v|^2 / m`` for unit-norm ``v``."""
        v = v / v.norm().clamp_min(1e-30)
        return float(self.jv(v).square().mean())


def random_direction(theta, generator):
    """Isotropic Gaussian direction, unit norm."""
    g = torch.randn(theta.shape, generator=generator, dtype=theta.dtype)
    return g / g.norm()


def lowrank_direction(named_shapes, generator, dtype=torch.float32):
    """Rank-one update ``a b^T`` of every weight matrix (biases untouched), unit norm.

    ``named_shapes`` lists ``(name, shape)`` in flat-parameter order, as
    ``model.named_parameters()`` gives them. A random low-rank adapter
    direction (LoRA-style tangent): each matrix moves only along one input and
    one output direction.
    """
    parts = []
    for name, shape in named_shapes:
        if len(shape) == 2 and name.endswith('weight'):
            a = torch.randn(shape[0], generator=generator, dtype=dtype)
            b = torch.randn(shape[1], generator=generator, dtype=dtype)
            parts.append(torch.outer(a, b).flatten() / (a.norm() * b.norm()))
        else:
            parts.append(torch.zeros(int(torch.Size(shape).numel()), dtype=dtype))
    d = torch.cat(parts)
    return d / d.norm()


def gradient_direction(objective, theta):
    """Unit-norm gradient of a scalar objective of flat theta (unprojected)."""
    g = torch.func.grad(objective)(theta.detach()).detach()
    return g / g.norm().clamp_min(1e-30)


def unit(v):
    return v / v.norm().clamp_min(1e-30)


@torch.no_grad()
def tangent_features(rep, theta, directions, x, chunk=2048):
    """Concatenated ``J_z(x) v`` for each direction ``v``: (rows, len(directions) * rep width).

    ``rep(theta, x)`` returns the representation. Rows are processed in chunks.
    """
    out = []
    for v in directions:
        blocks = []
        for lo in range(0, len(x), chunk):
            xb = x[lo:lo + chunk]
            blocks.append(jvp(lambda t: rep(t, xb), (theta,), (v,))[1])
        out.append(torch.cat(blocks))
    return torch.cat(out, dim=1)
