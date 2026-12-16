"""Matrix-free damped Gauss–Newton continuation, not an exact Hessian replica.

The projection solves (I + G / damping) d = g with G = J.T J / n, the
Gauss–Newton matrix of the mean squared teacher drift. With the default fixed
``damping`` the cutoff is absolute. ``relative_damping`` instead sets
``damping = relative_damping * lambda_max(G)``, estimated by power iteration,
so the cutoff is relative to the curvature spectrum (as in the source paper's
relative cutoff). All new arguments are optional; the defaults reproduce the
original behaviour exactly.
"""
import time
import torch
from torch.func import jvp, vjp, grad


def _add_time(info, key, start):
    if info is not None:
        info[key] = info.get(key, 0.0) + time.perf_counter() - start


def cg(matvec, b, iterations=20, rtol=1e-5, *, preconditioner=None, info=None, history=False):
    """Conjugate gradients for a symmetric positive definite ``matvec``.

    ``preconditioner`` is an optional callable applying M^-1 (for example a
    Jacobi diagonal). When ``info`` is a dict it receives ``cg_iterations`` and
    ``cg_relative_residual`` (unpreconditioned residual norm over ||b||). With
    ``history=True`` it also receives ``cg_residual_history``, the relative
    residual after every iteration (the recursively updated residual).
    """
    if preconditioner is not None:
        return _pcg(matvec, b, iterations, rtol, preconditioner, info, history)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r.dot(r)
    initial = rr.sqrt().item()
    if initial == 0:
        if info is not None:
            info.update(cg_iterations=0, cg_relative_residual=0.0)
        return x
    done = 0
    trace = [] if history else None
    for _ in range(iterations):
        ap = matvec(p)
        done += 1
        denom = p.dot(ap)
        if not torch.isfinite(denom) or denom <= 0:
            raise FloatingPointError("CG encountered nonpositive/nonfinite curvature")
        alpha = rr / denom
        x = x + alpha * p
        r = r - alpha * ap
        new_rr = r.dot(r)
        if trace is not None:
            trace.append(new_rr.sqrt().item() / initial)
        if new_rr.sqrt().item() <= rtol * initial:
            rr = new_rr
            break
        p = r + (new_rr / rr) * p
        rr = new_rr
    if info is not None:
        info.update(cg_iterations=done, cg_relative_residual=rr.sqrt().item() / initial)
        if trace is not None:
            info['cg_residual_history'] = trace
    return x


def _pcg(matvec, b, iterations, rtol, preconditioner, info, history=False):
    x = torch.zeros_like(b)
    r = b.clone()
    initial = r.norm().item()
    if initial == 0:
        if info is not None:
            info.update(cg_iterations=0, cg_relative_residual=0.0)
        return x
    z = preconditioner(r)
    p = z.clone()
    rz = r.dot(z)
    done = 0
    trace = [] if history else None
    for _ in range(iterations):
        ap = matvec(p)
        done += 1
        denom = p.dot(ap)
        if not torch.isfinite(denom) or denom <= 0:
            raise FloatingPointError("CG encountered nonpositive/nonfinite curvature")
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap
        if trace is not None:
            trace.append(r.norm().item() / initial)
        if r.norm().item() <= rtol * initial:
            break
        z = preconditioner(r)
        new_rz = r.dot(z)
        p = z + (new_rz / rz) * p
        rz = new_rz
    if info is not None:
        info.update(cg_iterations=done, cg_relative_residual=r.norm().item() / initial)
        if trace is not None:
            info['cg_residual_history'] = trace
    return x


def _gn_operator(output, theta, info=None):
    """Return (y, G-matvec) for G = J.T J / n, timing JVP and VJP into ``info``."""
    start = time.perf_counter()
    y, pullback = vjp(output, theta)
    _add_time(info, 'time_vjp', start)
    n = y.numel()
    def gv(v):
        s = time.perf_counter()
        _, jv = jvp(output, (theta,), (v,))
        _add_time(info, 'time_jvp', s)
        s = time.perf_counter()
        out = pullback(jv)[0]
        _add_time(info, 'time_vjp', s)
        return out / n
    return y, pullback, gv


def top_eigenvalue(output, theta, iterations=10, generator=None, start=None, info=None):
    """Power-iteration estimate of the top eigenvalue of G = J.T J / n.

    Returns ``(eigenvalue, eigenvector)``; pass the vector back as ``start`` to
    warm-start the next estimate. The Rayleigh quotient is a lower bound.
    """
    theta = theta.detach()
    _, _, gv = _gn_operator(output, theta, info)
    v = start if start is not None else torch.randn(
        theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    v = v / v.norm()
    value = 0.0
    for _ in range(max(1, iterations)):
        w = gv(v).detach()
        value = float(v.dot(w))
        norm = w.norm()
        if not torch.isfinite(norm) or norm == 0:
            break
        v = w / norm
    return value, v


def lanczos_spectrum(output, theta, iterations=60, generator=None, info=None):
    """Ritz values of G = J.T J / n from ``iterations`` Lanczos steps (full reorthogonalisation).

    The largest Ritz values converge first, so the top few are close to the top
    eigenvalues of G; the rest are a coarse picture of the spectrum. Also
    returns a Hutchinson-style trace estimate (mean Rayleigh quotient of the
    random start vector times the dimension). Matrix-free: one JVP and one VJP
    per step. Returns ``(ritz_values ascending, trace_estimate)``.
    """
    theta = theta.detach()
    _, _, gv = _gn_operator(output, theta, info)
    q = torch.randn(theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    q = q / q.norm()
    basis, alphas, betas = [q], [], []
    trace = None
    for _ in range(max(1, iterations)):
        w = gv(q).detach()
        a = w.dot(q)
        if trace is None:
            trace = float(a) * theta.numel()
        w = w - a * q - (betas[-1] * basis[-2] if betas else 0)
        for v in basis:            # full reorthogonalisation
            w = w - w.dot(v) * v
        alphas.append(float(a))
        beta = w.norm()
        if not torch.isfinite(beta) or beta <= 1e-12 * max(1.0, abs(float(a))):
            break
        betas.append(beta)
        q = w / beta
        basis.append(q)
    k = len(alphas)
    t = torch.diag(torch.tensor(alphas, dtype=torch.float64))
    if k > 1:
        off = torch.tensor([float(b) for b in betas[:k - 1]], dtype=torch.float64)
        t = t + torch.diag(off, 1) + torch.diag(off, -1)
    return torch.linalg.eigvalsh(t), trace


def gauss_newton_diagonal(output, theta, probes=4, generator=None, info=None):
    """Unbiased estimate of diag(J.T J / n) from Rademacher output probes (VJPs only)."""
    theta = theta.detach()
    start = time.perf_counter()
    y, pullback = vjp(output, theta)
    total = torch.zeros_like(theta)
    for _ in range(probes):
        u = torch.randint(0, 2, y.shape, generator=generator, device=y.device).to(y.dtype) * 2 - 1
        total += pullback(u)[0].detach().square()
    _add_time(info, 'time_vjp', start)
    return total / (probes * y.numel())


def soft_project(output, theta, direction, damping, iterations=20, *,
                 preconditioner=None, info=None, rtol=1e-5, history=False):
    """Solve (I + J.T J / (n * damping)) d = direction for mean MSE.

    ``preconditioner`` may be a tensor holding diag(J.T J / n); it is turned
    into a Jacobi preconditioner for the damped operator.
    """
    if damping <= 0:
        raise ValueError("damping must be positive")
    if info is None:
        y, pullback = vjp(output, theta)
        def mv(v):
            _, jv = jvp(output, (theta,), (v,))
            return (v + pullback(jv)[0] / (y.numel() * damping)).detach()
        return cg(mv, direction.detach(), iterations)
    _, _, gv = _gn_operator(output, theta, info)
    def mv(v):
        return (v + gv(v) / damping).detach()
    apply = None
    if preconditioner is not None:
        inverse = 1.0 / (1.0 + preconditioner.detach() / damping)
        apply = lambda r: r * inverse
    start = time.perf_counter()
    cg_info = {}
    d = cg(mv, direction.detach(), iterations, rtol, preconditioner=apply, info=cg_info,
           history=history)
    _add_time(info, 'time_cg', start)
    info.update(cg_info)
    return d


def projected_curvature(output, theta, direction):
    """Rayleigh quotient u.T G u / u.T u of a direction under G = J.T J / n.

    Half of it times a squared step length is the first-order teacher drift
    (mean half-MSE) of a step along ``direction``; a well-projected direction
    has a much smaller value than the raw objective gradient.
    """
    _, _, gv = _gn_operator(output, theta.detach())
    u = direction.detach()
    return float(u.dot(gv(u)) / u.dot(u))


def gauss_newton_matrix(output, theta, chunk=512, info=None):
    """Dense G = J.T J / n for the mean-MSE drift of ``output`` at ``theta``.

    ``output`` is a callable of theta, or a list of callables each covering a
    disjoint subset of rows (their outputs together are the preserved output;
    n is the total output count). Splitting by rows makes assembly much
    cheaper, because each one-hot cotangent then only back-propagates through
    its own rows. Jacobian rows are formed ``chunk`` at a time by vectorised
    VJPs and never stored whole. Practical up to about 2e4 parameters.
    """
    from torch.func import vmap
    outputs = output if isinstance(output, (list, tuple)) else [output]
    theta = theta.detach()
    p = theta.numel()
    G = torch.zeros(p, p, dtype=torch.float64)
    total = 0
    start = time.perf_counter()
    for out in outputs:
        y, pullback = vjp(out, theta)
        m = y.numel()
        total += m
        for lo in range(0, m, chunk):
            hi = min(m, lo + chunk)
            eye = torch.zeros(hi - lo, m, dtype=y.dtype, device=y.device)
            eye[torch.arange(hi - lo), torch.arange(lo, hi)] = 1
            rows = vmap(lambda u: pullback(u.reshape(y.shape))[0])(eye).detach().double()
            G += rows.T @ rows
    _add_time(info, 'time_gauss_newton', start)
    G.div_(total)
    return G.to(theta.dtype), total


def exact_soft_project(G, direction, damping, eig=None):
    """Exact (I + G / damping)^-1 direction by eigendecomposition of dense ``G``.

    Without ``eig`` it uses a Cholesky solve (several times cheaper than an
    eigendecomposition); pass ``eig=(values, vectors)`` from
    ``torch.linalg.eigh(G)`` to reuse a decomposition instead.
    Computed in float64 and returned in the direction's dtype.
    """
    if damping <= 0:
        raise ValueError("damping must be positive")
    g = direction.detach().double()
    if eig is None:
        A = torch.eye(G.shape[0], dtype=torch.float64) + G.double() / damping
        A = (A + A.T) / 2
        return torch.cholesky_solve(g[:, None], torch.linalg.cholesky(A))[:, 0].to(direction.dtype)
    w, V = eig[0].double(), eig[1].double()
    coef = (V.T @ g) / (1 + w.clamp_min(0) / damping)
    return (V @ coef).to(direction.dtype)


def output_kernel(output, theta, chunk=256):
    """Dense output-space kernel K = J J.T (m x m, float64) of ``output`` at ``theta``."""
    from torch.func import vmap
    theta = theta.detach()
    y, pullback = vjp(output, theta)
    m = y.numel()
    jt = lambda u: pullback(u.reshape(y.shape))[0]  # noqa: E731
    jv = lambda v: jvp(output, (theta,), (v,))[1].reshape(-1)  # noqa: E731
    K = torch.zeros(m, m, dtype=torch.float64)
    for lo in range(0, m, chunk):
        hi = min(m, lo + chunk)
        eye = torch.zeros(hi - lo, m, dtype=y.dtype)
        eye[torch.arange(hi - lo), torch.arange(lo, hi)] = 1
        K[lo:hi] = vmap(lambda u: jv(jt(u)))(eye).detach().double()
    return (K + K.T) / 2


def woodbury_soft_project(output, theta, direction, damping, chunk=256, info=None, kernel=None):
    """Exact (I + J.T J / (m * damping))^-1 direction through the m x m output-space system.

    d = g - J.T (m * damping * I + J J.T)^-1 J g. ``output`` should cover a row
    subsample small enough that the m x m kernel fits (m up to a few thousand);
    the result is the exact projection for that subsampled constraint, not for
    the full steering set. Pass ``kernel`` (from ``output_kernel``) to reuse K
    across directions or dampings at the same ``theta``.
    """
    theta = theta.detach()
    start = time.perf_counter()
    y, pullback = vjp(output, theta)
    m = y.numel()
    K = output_kernel(output, theta, chunk) if kernel is None else kernel
    g = direction.detach()
    rhs = jvp(output, (theta,), (g,))[1].reshape(-1).detach().double()
    u = torch.linalg.solve(K + m * damping * torch.eye(m, dtype=torch.float64), rhs)
    d = g - pullback(u.to(y.dtype).reshape(y.shape))[0].detach()
    _add_time(info, 'time_woodbury', start)
    return d


def continuation_step(theta, output, target, objective, *, damping=1e-3,
                      step_size=0.05, cg_steps=20, restore_steps=6,
                      tolerance=1e-4, min_step=1e-6, generator=None,
                      relative_damping=None, power_iterations=8,
                      precondition=None, diagonal_probes=4,
                      diagnostics=False, state=None, accept='objective',
                      cg_history=False, curvature=False, projection='cg',
                      exact_outputs=None):
    """Ascent step, restoration and backtracking. Step size is absolute L2 norm.

    Optional, backward-compatible extensions:

    * ``relative_damping``: if set, damping = relative_damping * lambda_max(G),
      with lambda_max from ``power_iterations`` power iterations. ``damping`` is
      then ignored.
    * ``precondition='jacobi'``: Jacobi-preconditioned CG using a Hutchinson
      estimate of diag(G) from ``diagonal_probes`` VJPs.
    * ``diagnostics=True``: the info dict also carries CG iterations, final CG
      relative residual, restoration iterations, backtracking counts, the
      damping used, the eigenvalue estimate and wall time split into
      gradient, power iteration, JVP, VJP, CG and restoration.
    * ``state``: a dict reused across calls to warm-start power iteration. If it
      holds a ``'generator'``, power iteration and diagonal probes draw from it
      instead of ``generator``, so ascent directions stay paired across solver
      settings.

    * ``accept``: ``'objective'`` (default) accepts a restored step only if the
      teacher drift is within ``tolerance`` and the steering objective has not
      decreased. ``'drift'`` accepts on the drift tolerance alone, as in the
      paper's Algorithm 1, so a walk can pass through steps that lower the
      objective. The info dict records ``objective_decreased`` either way.
    * ``cg_history=True``: the info dict carries ``cg_residual_history`` (relative
      residual after every CG iteration).
    * ``curvature=True``: the info dict carries ``gradient_curvature`` and
      ``projected_curvature``, the Rayleigh quotients of the raw ascent direction
      and of the projected direction under G (two extra matrix-vector products).

    * ``projection``: ``'cg'`` (default, matrix-free CG), ``'exact'`` (dense
      G and an eigendecomposition; small models only) or ``'woodbury'`` (exact
      solve in output space on the rows covered by ``exact_outputs``, which is
      then required and should be a row subsample). ``exact_outputs`` may also
      be a list of row-chunk callables for ``'exact'`` (faster assembly of the
      same G). The info dict then carries ``projection``; CG fields are absent.
      Damping and acceptance work as for CG.

    Any of these options, including ``accept='drift'``, implies ``diagnostics``.
    """
    if accept not in ('objective', 'drift'):
        raise ValueError("accept must be 'objective' or 'drift'")
    if projection not in ('cg', 'exact', 'woodbury'):
        raise ValueError("projection must be 'cg', 'exact' or 'woodbury'")
    if projection == 'woodbury' and exact_outputs is None:
        raise ValueError("projection='woodbury' needs exact_outputs (a row-subsample output)")
    if (relative_damping is not None or precondition is not None or state is not None
            or accept != 'objective' or cg_history or curvature or projection != 'cg'):
        diagnostics = True
    if not diagnostics:
        return _continuation_step_legacy(theta, output, target, objective, damping=damping,
            step_size=step_size, cg_steps=cg_steps, restore_steps=restore_steps,
            tolerance=tolerance, min_step=min_step, generator=generator)
    if precondition not in (None, 'jacobi'):
        raise ValueError("precondition must be None or 'jacobi'")
    if relative_damping is not None and relative_damping <= 0:
        raise ValueError("relative_damping must be positive")
    wall = time.perf_counter()
    theta = theta.detach()
    target = target.detach()
    diag = {}
    def drift(t):
        return (output(t) - target).square().mean() / 2
    start = time.perf_counter()
    g = grad(objective)(theta).detach() if objective is not None else torch.randn(
        theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    if g.norm() < 1e-12:
        g = torch.randn(theta.shape, device=theta.device, dtype=theta.dtype, generator=generator)
    diag['time_gradient'] = time.perf_counter() - start
    estimator = state.get('generator', generator) if state is not None else generator
    used = damping
    if relative_damping is not None:
        start = time.perf_counter()
        warm = state.get('eigenvector') if state is not None else None
        lam, vec = top_eigenvalue(output, theta, power_iterations, estimator, warm)
        if state is not None:
            state['eigenvector'] = vec
        diag['time_power'] = time.perf_counter() - start
        diag['top_eigenvalue'] = lam
        used = relative_damping * max(lam, 1e-12)
    diag['damping'] = used
    pre = None
    if precondition == 'jacobi':
        start = time.perf_counter()
        pre = gauss_newton_diagonal(output, theta, diagonal_probes, estimator)
        diag['time_preconditioner'] = time.perf_counter() - start
    diag['projection'] = projection
    if projection == 'exact':
        G, _ = gauss_newton_matrix(exact_outputs or output, theta, info=diag)
        start = time.perf_counter()
        d = exact_soft_project(G, g, used)
        diag['time_exact_solve'] = time.perf_counter() - start
    elif projection == 'woodbury':
        d = woodbury_soft_project(exact_outputs, theta, g, used, info=diag)
    else:
        d = soft_project(output, theta, g, used, cg_steps, preconditioner=pre, info=diag,
                         history=cg_history)
    diag['projected_cosine'] = float(d.dot(g) / (d.norm() * g.norm() + 1e-30))
    if curvature:
        start = time.perf_counter()
        diag['gradient_curvature'] = projected_curvature(output, theta, g)
        diag['projected_curvature'] = (projected_curvature(output, theta, d)
                                       if torch.isfinite(d).all() and d.norm() > 0 else float('nan'))
        diag['time_curvature'] = time.perf_counter() - start
    diag.setdefault('time_jvp', 0.0)
    diag.setdefault('time_vjp', 0.0)
    if not torch.isfinite(d).all() or d.norm() < 1e-12:
        diag.update(restore_iterations=0, backtracks=0, line_search_halvings=0,
                    time_restore=0.0, wall_time=time.perf_counter() - wall)
        return theta, {'accepted': False, 'drift': float(drift(theta)), 'step_size': 0.0,
                       'objective_decreased': False, **diag}
    d = d / d.norm()
    drift_grad = grad(drift)
    old_score = float(objective(theta)) if objective is not None else None
    eta = step_size
    restores = backtracks = halvings = 0
    start = time.perf_counter()
    result = None
    while eta >= min_step:
        t = (theta + eta*d).detach()
        for _ in range(restore_steps):
            restores += 1
            loss = drift(t).detach()
            rg = drift_grad(t).detach()
            alpha = 1.0
            for _ in range(12):
                proposal = (t - alpha*rg).detach()
                if drift(proposal) <= loss:
                    t = proposal
                    break
                alpha *= 0.5
                halvings += 1
        loss = float(drift(t))
        score = float(objective(t)) if objective is not None else None
        decreased = score is not None and score < old_score - 1e-7
        if loss <= tolerance and (accept == 'drift' or not decreased):
            result = t, {'accepted': True, 'drift': loss, 'step_size': eta, 'objective': score,
                         'objective_decreased': decreased}
            break
        eta *= 0.5
        backtracks += 1
    if result is None:
        result = theta, {'accepted': False, 'drift': float(drift(theta)), 'step_size': 0.0,
                         'objective': old_score, 'objective_decreased': False}
    diag.update(restore_iterations=restores, backtracks=backtracks, line_search_halvings=halvings,
                time_restore=time.perf_counter() - start, wall_time=time.perf_counter() - wall)
    result[1].update(diag)
    return result


def _continuation_step_legacy(theta, output, target, objective, *, damping=1e-3,
                              step_size=0.05, cg_steps=20, restore_steps=6,
                              tolerance=1e-4, min_step=1e-6, generator=None):
    """The original solver, kept verbatim so default calls are bit-for-bit unchanged."""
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
