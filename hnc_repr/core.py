"""Matrix-free damped Gauss–Newton continuation, not an exact Hessian replica."""
import torch
from torch.func import jvp, vjp, grad


def cg(matvec, b, iterations=20, rtol=1e-5):
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r.dot(r)
    initial = rr.sqrt().item()
    if initial == 0:
        return x
    for _ in range(iterations):
        ap = matvec(p)
        denom = p.dot(ap)
        if not torch.isfinite(denom) or denom <= 0:
            raise FloatingPointError("CG encountered nonpositive/nonfinite curvature")
        alpha = rr / denom
        x = x + alpha * p
        r = r - alpha * ap
        new_rr = r.dot(r)
        if new_rr.sqrt().item() <= rtol * initial:
            break
        p = r + (new_rr / rr) * p
        rr = new_rr
    return x


def soft_project(output, theta, direction, damping, iterations=20):
    """Solve (I + J.T J / (n * damping)) d = direction for mean MSE."""
    if damping <= 0:
        raise ValueError("damping must be positive")
    y, pullback = vjp(output, theta)
    def mv(v):
        _, jv = jvp(output, (theta,), (v,))
        return (v + pullback(jv)[0] / (y.numel() * damping)).detach()
    return cg(mv, direction.detach(), iterations)


def continuation_step(theta, output, target, objective, *, damping=1e-3,
                      step_size=0.05, cg_steps=20, restore_steps=6,
                      tolerance=1e-4, min_step=1e-6, generator=None):
    """Ascent step, restoration and backtracking. Step size is absolute L2 norm."""
    theta = theta.detach()
    target = target.detach()
    def drift(t):
        return (output(t) - target).square().mean() / 2
    g = grad(objective)(theta).detach() if objective is not None else torch.randn(
        theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    if g.norm() < 1e-12:
        g = torch.randn(theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    d = soft_project(output, theta, g, damping, cg_steps)
    if not torch.isfinite(d).all() or d.norm() < 1e-12:
        return theta, {'accepted': False, 'drift': float(drift(theta)), 'step_size': 0.0}
    d = d / d.norm()
    # Restore by backtracked gradient descent on the same teacher target.
    drift_grad = grad(drift)
    old_score = float(objective(theta)) if objective is not None else None
    eta = step_size
    while eta >= min_step:
        t = (theta + eta*d).detach()
        for _ in range(restore_steps):
            loss = drift(t).detach()
            rg = drift_grad(t).detach()
            alpha = 1.0
            for _ in range(12):
                proposal = (t - alpha*rg).detach()
                if drift(proposal) <= loss:
                    t = proposal
                    break
                alpha *= 0.5
        loss = float(drift(t))
        score = float(objective(t)) if objective is not None else None
        if loss <= tolerance and (score is None or score >= old_score - 1e-7):
            return t, {'accepted': True, 'drift': loss, 'step_size': eta, 'objective': score}
        eta *= 0.5
    return theta, {'accepted': False, 'drift': float(drift(theta)), 'step_size': 0.0, 'objective': old_score}
