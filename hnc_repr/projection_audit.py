"""Representation-freedom diagnostics for HNC walks (round 3b, K1).

The soft null-space projection keeps the preserved output (reconstruction and
mask logits) nearly fixed. That does not mean the probed representation gains
anything a linear probe can use: with a full-column-rank linear head, an
exactly preserved output forces the member embedding to be an affine function
of the anchor's on the constrained rows. These helpers measure how far a
member, or a single projected direction, escapes that.

Main entry points:

* ``representation_freedom_report``: the standard walk diagnostics of the
  round 3b shared rules for one member (held-out teacher MSE, affine and
  kernel R² of member on anchor, out-of-sample residual novelty, relative
  representation change, decoder-Jacobian spectrum and effective rank).
* ``non_affine_fraction``: the share of a representation change field that is
  not an affine function of the anchor representation.
* ``null_space_observability``: for an orthonormal basis of the near-null
  eigenspace of G, how much each direction moves a representation, and how
  much of that movement is affine in the anchor.
* ``TabularTaps``: functional access to every hidden layer and the heads of a
  ``tabular.TabularEncoder`` (or ``pretraining.make_encoder`` model) at any
  flat parameter vector.

Everything is evaluated on rows the caller chooses; pass rows disjoint from the
steering rows for out-of-sample numbers.
"""
import numpy as np
import torch
from torch.func import functional_call, vjp, vmap
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV

from .objectives import residual_novelty


def _np(a):
    return a.detach().cpu().double().numpy() if torch.is_tensor(a) else np.asarray(a, dtype=float)


def affine_r2(z1, z0):
    """Variance-weighted OLS R² of ``z1`` on ``[z0, 1]`` (fitted and scored on the same rows).

    1 means ``z1`` is an affine function of ``z0`` on these rows. Use more rows
    than ``z0`` has columns; with few rows the fit is optimistic.
    """
    z1, z0 = _np(z1), _np(z0)
    x = np.c_[z0, np.ones(len(z0))]
    coef, *_ = np.linalg.lstsq(x, z1, rcond=None)
    res = z1 - x @ coef
    return float(1 - res.var(0).sum() / max(z1.var(0).sum(), 1e-30))


def kernel_r2(z1, z0, seed=0):
    """Out-of-sample R² of an RBF kernel ridge regression of ``z1`` on ``z0``.

    Fitted on a random half of the rows (gamma and alpha by 3-fold CV on that
    half, gamma relative to the median-distance heuristic) and scored,
    variance-weighted over output columns, on the other half. High kernel R²
    with low affine R² means a nonlinear reparametrisation of the anchor.
    """
    z1, z0 = _np(z1), _np(z0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(z0))
    a, b = perm[:len(perm) // 2], perm[len(perm) // 2:]
    mu, sd = z0[a].mean(0), z0[a].std(0) + 1e-12
    xa, xb = (z0[a] - mu) / sd, (z0[b] - mu) / sd
    ym, ys = z1[a].mean(0), z1[a].std(0) + 1e-12
    ya = (z1[a] - ym) / ys
    d2 = ((xa[:, None] - xa[None]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]) if (d2 > 0).any() else 1.0
    grid = {'gamma': [g / med for g in (0.25, 1.0, 4.0)], 'alpha': [1e-3, 1e-2, 1e-1, 1.0]}
    search = GridSearchCV(KernelRidge(kernel='rbf'), grid, cv=3).fit(xa, ya)
    pred = search.predict(xb) * ys + ym
    res = z1[b] - pred
    return float(1 - res.var(0).sum() / max(z1[b].var(0).sum(), 1e-30))


def effective_rank(singular_values):
    """Entropy effective rank (exp of the entropy of normalised squared values) and thresholded counts."""
    s = np.sort(_np(singular_values))[::-1]
    e = s ** 2
    total = e.sum()
    if total <= 0:
        return {'entropy_rank': 0.0, 'rank_1e-2': 0, 'rank_1e-3': 0}
    p = e[e > 0] / total
    return {'entropy_rank': float(np.exp(-(p * np.log(p)).sum())),
            'rank_1e-2': int((s > 1e-2 * s[0]).sum()), 'rank_1e-3': int((s > 1e-3 * s[0]).sum())}


def decoder_jacobian_spectrum(head, z, rows=64, seed=0):
    """Singular values of the decoder Jacobian d head(z) / dz, averaged over up to ``rows`` rows.

    ``head`` maps a (batch, E) tensor to (batch, outputs). For a linear head
    the Jacobian is the weight matrix at every row. Returns the mean sorted
    singular values and their effective rank, plus the mean per-row entropy
    effective rank.
    """
    z = z.detach()
    if len(z) > rows:
        idx = torch.as_tensor(np.random.default_rng(seed).choice(len(z), rows, replace=False))
        z = z[idx]
    single = lambda v: head(v[None])[0]  # noqa: E731
    jac = vmap(torch.func.jacrev(single))(z)                # rows x outputs x E
    sv = torch.linalg.svdvals(jac.double())                 # rows x min(outputs, E)
    per_row = [effective_rank(s)['entropy_rank'] for s in sv]
    mean_sv = sv.mean(0).numpy()
    return {'singular_values': [float(v) for v in mean_sv], **effective_rank(mean_sv),
            'mean_row_entropy_rank': float(np.mean(per_row)),
            'min_over_max': float(mean_sv[-1] / max(mean_sv[0], 1e-30))}


def relative_change(z1, z0):
    z1, z0 = _np(z1), _np(z0)
    return float(np.linalg.norm(z1 - z0) / max(np.linalg.norm(z0), 1e-30))


def non_affine_fraction(dz, z0):
    """Share of the energy of change fields ``dz`` that is not affine in ``z0``.

    ``dz`` is (rows, E) or (k, rows, E): k change fields over the same rows.
    Each field's columns are regressed on ``[z0, 1]`` (rows x (E0 + 1)); the
    result is residual energy over total energy, pooled over fields. Returns
    ``(pooled_fraction, per_field_fractions)``.
    """
    dz = _np(dz)
    if dz.ndim == 2:
        dz = dz[None]
    x = np.c_[_np(z0), np.ones(dz.shape[1])]
    q, _ = np.linalg.qr(x)
    flat = dz.transpose(1, 0, 2).reshape(dz.shape[1], -1)  # rows x (k * E)
    res = flat - q @ (q.T @ flat)
    res = res.reshape(dz.shape[1], dz.shape[0], -1).transpose(1, 0, 2)
    tot = (dz ** 2).sum(axis=(1, 2))
    out = (res ** 2).sum(axis=(1, 2))
    return float(out.sum() / max(tot.sum(), 1e-30)), out / np.maximum(tot, 1e-30)


def jacobian(fn, theta, chunk=512):
    """Dense Jacobian (fn(theta).numel() x theta.numel()) by chunked vectorised VJPs."""
    theta = theta.detach()
    y, pullback = vjp(fn, theta)
    m = y.numel()
    rows = []
    for lo in range(0, m, chunk):
        hi = min(m, lo + chunk)
        eye = torch.zeros(hi - lo, m, dtype=y.dtype)
        eye[torch.arange(hi - lo), torch.arange(lo, hi)] = 1
        rows.append(vmap(lambda u: pullback(u.reshape(y.shape))[0])(eye).detach())
    return torch.cat(rows), y.detach()


def null_space_observability(eigenvalues, eigenvectors, cutoff, representations,
                             invisible=1e-2):
    """How much the near-null eigenspace of G moves each representation.

    ``eigenvalues``/``eigenvectors`` come from ``torch.linalg.eigh(G)``;
    directions with eigenvalue below ``cutoff`` form the near-null space.
    ``representations`` maps a name to ``(J, z0)``: J is the dense Jacobian of
    that representation on some rows (rows*E x p, from ``jacobian``) and z0 the
    anchor representation on the same rows (rows x E).

    For each representation it reports the near-null dimension, the fraction
    of near-null directions whose change norm is below ``invisible`` times the
    RMS change over all parameter directions (representation-invisible
    symmetries), the numerical rank of the change map restricted to the
    near-null space, the share of near-null energy (relative to an isotropic
    parameter direction) and the pooled non-affine fraction of the change.
    """
    w = eigenvalues.double()
    V = eigenvectors.double()
    null = V[:, w < cutoff]
    out = {'parameters': int(V.shape[0]), 'near_null_dimension': int(null.shape[1]),
           'constrained_rank': int((w >= cutoff).sum())}
    for name, (J, z0) in representations.items():
        J = J.double()
        rows, dim = z0.shape
        rms = float(J.square().sum().div(J.shape[1]).sqrt())
        M = J @ null                                        # (rows * E) x k
        norms = M.norm(dim=0)
        s = torch.linalg.svdvals(M)
        frac, _ = non_affine_fraction(M.T.reshape(-1, rows, dim), z0)
        out[name] = {
            'rms_change_per_direction': rms,
            'invisible_fraction': float((norms < invisible * rms).float().mean()),
            'null_energy_share': float(norms.square().mean() / max(rms ** 2, 1e-30)),
            'change_rank_1e-3': int((s > 1e-3 * s[0]).sum()) if len(s) else 0,
            'change_dimension_max': int(min(M.shape)),
            'non_affine_fraction': frac,
        }
    return out


def representation_freedom_report(member, anchor, rows, *, teacher_inputs=None,
                                  steering_rows=None, head=None, kernel=False, seed=0):
    """Standard round 3b walk diagnostics for one member against the anchor.

    ``member`` and ``anchor`` map a row tensor to ``(output, z)`` (the
    ``TabularEncoder.forward`` contract; z is the probed representation).
    ``rows`` should be disjoint from the steering rows. ``teacher_inputs``
    (default ``rows``) are the inputs on which output drift is measured, for
    example clean plus corrupted hold-out rows. ``steering_rows`` adds the
    in-sample novelty for comparison. ``head`` (z -> output for the member)
    adds the decoder-Jacobian spectrum. ``kernel=True`` adds kernel R².
    """
    with torch.no_grad():
        z1, z0 = member(rows)[1], anchor(rows)[1]
        ti = rows if teacher_inputs is None else teacher_inputs
        drift = float((member(ti)[0] - anchor(ti)[0]).square().mean())
        out = {'heldout_teacher_mse': drift, 'affine_r2': affine_r2(z1, z0),
               'novelty_out_of_sample': float(residual_novelty(z1, z0)),
               'relative_change': relative_change(z1, z0)}
        if steering_rows is not None:
            out['novelty_in_sample'] = float(residual_novelty(member(steering_rows)[1],
                                                              anchor(steering_rows)[1]))
    if kernel:
        out['kernel_r2'] = kernel_r2(z1, z0, seed)
    if head is not None:
        out['decoder'] = decoder_jacobian_spectrum(head, z1, seed=seed)
    return out


class TabularTaps:
    """Functional views of a ``TabularEncoder``-style model at a flat parameter vector.

    ``layers(theta, x)`` returns the backbone activations after every
    nonlinearity followed by the embedding z; ``head(theta)`` returns a
    callable z -> concatenated head outputs; ``forward(theta)`` returns a
    callable x -> (output, z). The flat layout is that of
    ``tabular.functional_model``.
    """

    def __init__(self, model):
        self.model = model
        self.specs = [(n, p.shape, p.numel()) for n, p in model.named_parameters()]
        self.theta0 = torch.cat([p.detach().flatten() for p in model.parameters()])

    def params(self, theta):
        out, offset = {}, 0
        for name, shape, n in self.specs:
            out[name] = theta[offset:offset + n].reshape(shape)
            offset += n
        return out

    @staticmethod
    def _sub(params, prefix):
        return {k[len(prefix) + 1:]: v for k, v in params.items() if k.startswith(prefix + '.')}

    def layers(self, theta, x):
        p = self._sub(self.params(theta), 'backbone')
        taps, h = [], x
        layers = list(self.model.backbone)
        for i, layer in enumerate(layers):
            h = functional_call(layer, self._sub(p, str(i)), (h,))
            if not isinstance(layer, torch.nn.Linear) or i == len(layers) - 1:
                taps.append(h)
        return taps

    def head(self, theta):
        p = self.params(theta)
        rec, mask = self._sub(p, 'reconstruction'), self._sub(p, 'mask')

        def run(z):
            return torch.cat([functional_call(self.model.reconstruction, rec, (z,)),
                              functional_call(self.model.mask, mask, (z,))], dim=1)
        return run

    def forward(self, theta):
        params = self.params(theta)
        return lambda x: functional_call(self.model, params, (x,))

    def linear_head_weight(self, theta):
        """Stacked [reconstruction; mask] weight matrix for linear heads, else None."""
        if not (isinstance(self.model.reconstruction, torch.nn.Linear)
                and isinstance(self.model.mask, torch.nn.Linear)):
            return None
        p = self.params(theta)
        return torch.cat([p['reconstruction.weight'], p['mask.weight']]).detach()
