"""Baselines for H2: unprojected perturb-then-restore and diversity-regularised distillation.

Both reuse the teacher-drift definition of ``core.continuation_step`` (half mean
squared error of the full source output against the anchor's output on fixed
steering inputs), so drift tolerances are comparable across methods.
"""
import time
import torch
from torch import nn
from torch.func import grad
from .objectives import linear_cka
from .tabular import TabularEncoder, corrupt


def _restore(theta, drift, drift_grad, restore_steps):
    """Backtracked gradient descent on drift, identical to the loop in core.continuation_step."""
    t = theta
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
    return t


def perturb_restore_step(theta, output, target, *, step_size=0.05, restore_steps=6,
                         tolerance=1e-4, min_step=1e-6, generator=None):
    """Random unit-norm perturbation with no curvature projection, then restoration.

    The control for ``continuation_step(objective=None)``: same restoration and
    backtracking, but the direction is not filtered through the damped
    Gauss–Newton solve, so it is not biased towards low-curvature directions.
    """
    theta = theta.detach()
    target = target.detach()

    def drift(t):
        return (output(t) - target).square().mean() / 2
    d = torch.randn(theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    d = d / d.norm()
    drift_grad = grad(drift)
    eta = step_size
    while eta >= min_step:
        t = _restore((theta + eta*d).detach(), drift, drift_grad, restore_steps)
        loss = float(drift(t))
        if loss <= tolerance:
            return t, {'accepted': True, 'drift': loss, 'step_size': eta, 'objective': None}
        eta *= 0.5
    return theta, {'accepted': False, 'drift': float(drift(theta)), 'step_size': 0.0, 'objective': None}


@torch.enable_grad()
def diversity_distill(teacher, pool, existing, steer, *, width, embedding, steps=300,
                      diversity=1.0, lr=1e-3, batch=128, probability=0.3, seed=0):
    """Train a fresh student to match teacher outputs plus a CKA penalty to existing members.

    Distillation inputs are clean and freshly corrupted rows from ``pool`` (the
    pretraining partition); no labels are used. ``existing`` is a list of
    embedding matrices of the current members on ``steer``; the penalty is
    ``diversity * mean_k CKA(student(steer), existing_k)``.
    Returns the trained student and a log dict with final losses and wall time.
    """
    start = time.perf_counter()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    student = TabularEncoder(pool.shape[1], width, embedding)
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    blocks = [b.detach() for b in existing]
    for _ in range(steps):
        x = pool[torch.randint(len(pool), (min(batch, len(pool)),), generator=gen)]
        xc, _ = corrupt(x, pool, probability, gen)
        inputs = torch.cat([x, xc])
        with torch.no_grad():
            target = teacher(inputs)[0]
        distill = (student(inputs)[0] - target).square().mean() / 2
        loss = distill
        if diversity > 0 and blocks:
            z = student(steer)[1]
            penalty = torch.stack([linear_cka(z, b) for b in blocks]).mean()
            loss = loss + diversity*penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
    student.eval()
    with torch.no_grad():
        final_cka = (torch.stack([linear_cka(student(steer)[1], b) for b in blocks]).mean().item()
                     if blocks else None)
    return student, {'distill_loss': float(distill), 'mean_cka_to_existing': final_cka,
                     'wall_time': time.perf_counter() - start}
