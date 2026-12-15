import torch


def center(z):
    return z - z.mean(dim=0, keepdim=True)


def linear_cka(a, b):
    a, b = center(a), center(b)
    cross = (a.T @ b).square().sum()
    den = (a.T @ a).norm() * (b.T @ b).norm()
    return cross / den.clamp_min(1e-12)


def residual_novelty(z, existing, ridge=1e-3):
    """In-sample residual fraction; also measure on independent inputs."""
    z, e = center(z), center(existing)
    # Regularisation scaled to average feature energy.
    lam = ridge * e.square().sum().div(e.shape[1]).clamp_min(1e-12)
    if e.shape[1] <= e.shape[0]:
        eye = torch.eye(e.shape[1], device=e.device, dtype=e.dtype)
        residual = z - e @ torch.linalg.solve(e.T @ e + lam*eye, e.T @ z)
    else:
        k = e @ e.T
        eye = torch.eye(k.shape[0], device=k.device, dtype=k.dtype)
        residual = lam*torch.linalg.solve(k + lam*eye, z)
    return residual.square().sum() / z.square().sum().clamp_min(1e-12)


def logdet_gain(z, existing, ridge=0.1):
    def kernel(f):
        f = center(f)
        return f @ f.T / f.square().sum().clamp_min(1e-12) * f.shape[0]
    k = kernel(existing)
    base = k + ridge*torch.eye(k.shape[0], device=k.device, dtype=k.dtype)
    return (torch.linalg.slogdet(base + kernel(z))[1] - torch.linalg.slogdet(base)[1]) / k.shape[0]
