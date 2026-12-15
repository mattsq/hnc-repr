"""Structured novelty: masked-column pseudo-task objective (H3).

For each pseudo-task column ``j`` the column is withheld from the encoder input
(set to the pretraining mean, which is 0 after ``preprocess``), every member
encodes the masked rows, and a ridge readout predicts the withheld column from
the features. The readout is solved in closed form on one half of the rows and
scored on the other half (and the reverse), so the objective is cross-fitted
and differentiable through ``torch.linalg.solve``.

The objective rewards *joint* ensemble improvement: the masked-column loss of
``[existing members, candidate]`` is compared with the loss of the existing
members alone. Pseudo-task columns are split into steering and held-out
families so that transfer can be measured on columns never used for steering.
No downstream labels enter anything in this module.
"""
from dataclasses import dataclass
import torch


def mask_column(x, column, fill=0.):
    """Return a copy of ``x`` with ``column`` replaced by ``fill``."""
    out = x.clone()
    out[:, column] = fill
    return out


def masked_inputs(x, columns, fill=0.):
    """Stack masked copies of ``x``: shape (len(columns) * n, d)."""
    return torch.cat([mask_column(x, j, fill) for j in columns], dim=0)


def ridge_fit_predict(z_fit, y_fit, z_eval, ridge=1e-2):
    """Closed-form ridge with intercept; returns predictions on ``z_eval``.

    ``ridge`` is relative to the average per-feature energy of ``z_fit`` so the
    penalty is invariant to the overall feature scale, as in
    ``objectives.residual_novelty``.
    """
    mu_z, mu_y = z_fit.mean(0, keepdim=True), y_fit.mean(0, keepdim=True)
    a, b = z_fit - mu_z, y_fit - mu_y
    lam = ridge * a.square().sum().div(a.shape[1]).clamp_min(1e-12)
    eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
    w = torch.linalg.solve(a.T @ a + lam * eye, a.T @ b)
    return (z_eval - mu_z) @ w + mu_y


def crossfit_loss(z, y, ridge=1e-2, folds=2):
    """Cross-fitted normalised MSE (1 - R^2 style) of a ridge readout.

    Rows are split into contiguous folds; each fold is predicted by a readout
    fitted on the other folds. Loss is divided by the target variance so tasks
    with different scales contribute equally.
    """
    n = z.shape[0]
    if n < 2 * folds:
        raise ValueError('need at least two rows per fold')
    edges = [round(i * n / folds) for i in range(folds + 1)]
    idx = torch.arange(n, device=z.device)
    errs = []
    for k in range(folds):
        test = (idx >= edges[k]) & (idx < edges[k + 1])
        pred = ridge_fit_predict(z[~test], y[~test], z[test], ridge)
        errs.append((pred - y[test]).square().sum(0))
    mse = torch.stack(errs).sum(0) / n
    return mse / y.var(0, unbiased=False).clamp_min(1e-12)


@dataclass
class PseudoTaskSpec:
    steering: list
    heldout: list
    excluded: list

    def check(self, columns):
        s, h, e = map(set, (self.steering, self.heldout, self.excluded))
        if s & h or s & e or h & e:
            raise ValueError('steering, held-out and excluded columns must be disjoint')
        if not s or not h:
            raise ValueError('need at least one steering and one held-out column')
        if max(s | h | e) >= columns or min(s | h | e) < 0:
            raise ValueError('column index out of range')
        return self


def pseudo_task_spec(dataset, columns):
    """Column families per dataset.

    synthetic: the downstream label is a function of columns 0-3, so 0-3 are
    excluded to avoid leaking the downstream task; 4-7 are pure noise
    (unpredictable) and also excluded. Columns 8-19 are noisy copies of 0-3;
    8-13 steer, 14-19 are held out.

    breast-cancer: 30 columns are 10 measurement types x (mean, se, worst).
    Whole measurement families are held out: even types (radius, perimeter,
    smoothness, concavity, symmetry) steer, odd types (texture, area,
    compactness, concave points, fractal dimension) are held out.

    other tables: even columns steer, odd columns are held out.
    """
    if dataset == 'synthetic':
        spec = PseudoTaskSpec(list(range(8, 14)), list(range(14, 20)), list(range(0, 8)))
    elif dataset == 'breast-cancer':
        steer = [g * 10 + m for g in range(3) for m in (0, 2, 4, 6, 8)]
        held = [g * 10 + m for g in range(3) for m in (1, 3, 5, 7, 9)]
        spec = PseudoTaskSpec(sorted(steer), sorted(held), [])
    else:
        spec = PseudoTaskSpec(list(range(0, columns, 2)), list(range(1, columns, 2)), [])
    return spec.check(columns)


def masked_targets(x, columns):
    """Column-wise targets matching ``masked_inputs`` blocks: list of (n,) tensors."""
    return [x[:, j] for j in columns]


def pseudo_task_losses(feature_fn, x, columns, ridge=1e-2, folds=2):
    """Per-column cross-fitted loss of features from ``feature_fn(masked_x)``.

    ``feature_fn`` maps a (k*n, d) batch to (k*n, f) features.
    """
    n = x.shape[0]
    z = feature_fn(masked_inputs(x, columns))
    return torch.stack([crossfit_loss(z[i * n:(i + 1) * n], x[:, j:j + 1], ridge, folds)[0]
                        for i, j in enumerate(columns)])


def make_pseudo_task_objective(run, existing_thetas, x, columns, ridge=1e-2, folds=2):
    """Objective(theta) = mean over columns of (loss_existing - loss_joint).

    ``run(theta, x)`` returns (outputs, embedding). Existing-member features on
    the masked inputs are computed once and held fixed.
    """
    mx = masked_inputs(x, columns)
    n = x.shape[0]
    with torch.no_grad():
        existing = torch.cat([run(t, mx)[1] for t in existing_thetas], dim=1)
        base = torch.stack([crossfit_loss(existing[i * n:(i + 1) * n], x[:, j:j + 1], ridge, folds)[0]
                            for i, j in enumerate(columns)])

    def objective(theta):
        z = torch.cat([existing, run(theta, mx)[1]], dim=1)
        joint = torch.stack([crossfit_loss(z[i * n:(i + 1) * n], x[:, j:j + 1], ridge, folds)[0]
                             for i, j in enumerate(columns)])
        return (base - joint).mean()

    objective.base_loss = base
    return objective
