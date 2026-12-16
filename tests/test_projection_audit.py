import numpy as np
import pytest
import torch

from hnc_repr.core import (continuation_step, exact_soft_project, gauss_newton_matrix,
                           soft_project, woodbury_soft_project)
from hnc_repr.projection_audit import (TabularTaps, affine_r2, decoder_jacobian_spectrum,
                                       effective_rank, jacobian, kernel_r2, non_affine_fraction,
                                       null_space_observability, representation_freedom_report)
from hnc_repr.tabular import TabularEncoder, functional_model


def _linear(seed=0, m=7, p=5):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(m, p, generator=g, dtype=torch.float64)
    return A, torch.randn(p, generator=g, dtype=torch.float64)


def test_gauss_newton_matrix_matches_dense_and_row_chunks():
    A, t = _linear()
    G, n = gauss_newton_matrix(lambda v: A @ v, t, chunk=3)
    torch.testing.assert_close(G, A.T @ A / 7)
    assert n == 7
    chunks = [lambda v: A[:4] @ v, lambda v: A[4:] @ v]
    G2, n2 = gauss_newton_matrix(chunks, t)
    torch.testing.assert_close(G2, G)
    assert n2 == 7


def test_exact_soft_project_matches_solve_both_routes():
    A, t = _linear()
    g = torch.arange(5, dtype=torch.float64)
    G = A.T @ A / 7
    expected = torch.linalg.solve(torch.eye(5, dtype=A.dtype) + G / .1, g)
    torch.testing.assert_close(exact_soft_project(G, g, .1), expected)
    torch.testing.assert_close(exact_soft_project(G, g, .1, torch.linalg.eigh(G)), expected)
    torch.testing.assert_close(soft_project(lambda v: A @ v, t, g, .1, 50), expected)


def test_woodbury_matches_dense():
    A, t = _linear(m=3, p=6)
    g = torch.randn(6, dtype=torch.float64)
    G = A.T @ A / 3
    torch.testing.assert_close(woodbury_soft_project(lambda v: A @ v, t, g, .05),
                               exact_soft_project(G, g, .05))


def test_continuation_step_exact_and_woodbury_stay_in_null_space():
    t = torch.zeros(3)
    out = lambda v: v[:1]  # noqa: E731
    for kw in ({'projection': 'exact'}, {'projection': 'woodbury', 'exact_outputs': out}):
        new, info = continuation_step(t, out, torch.zeros(1), lambda v: v[1], step_size=.1, **kw)
        assert info['accepted'] and new[1] > 0 and abs(float(new[0])) < 1e-6
        assert info['projection'] == kw['projection'] and 'cg_iterations' not in info
    with pytest.raises(ValueError):
        continuation_step(t, out, torch.zeros(1), None, projection='woodbury')
    with pytest.raises(ValueError):
        continuation_step(t, out, torch.zeros(1), None, projection='bogus')


def test_affine_measures():
    rng = np.random.default_rng(0)
    z0 = rng.normal(size=(200, 4))
    z1 = z0 @ rng.normal(size=(4, 3)) + 2
    assert affine_r2(z1, z0) > 1 - 1e-9
    assert affine_r2(rng.normal(size=(200, 3)), z0) < .1
    frac, per = non_affine_fraction(np.stack([z1, rng.normal(size=(200, 3))]), z0)
    assert per[0] < 1e-9 and per[1] > .9 and 0 < frac < 1
    z = rng.normal(size=(400, 2))
    target = np.sin(2 * z)
    assert kernel_r2(target, z) > .9 > affine_r2(target, z)


def test_effective_rank():
    r = effective_rank([1, 1, 1, 0])
    assert abs(r['entropy_rank'] - 3) < 1e-9 and r['rank_1e-3'] == 3


def test_taps_match_model_and_linear_head_spectrum():
    torch.manual_seed(0)
    model = TabularEncoder(6, 8, 3).eval()
    taps = TabularTaps(model)
    t0, run = functional_model(model)
    torch.testing.assert_close(taps.theta0, t0)
    x = torch.randn(10, 6)
    out, z = model(x)
    layers = taps.layers(t0, x)
    assert [h.shape[1] for h in layers] == [8, 8, 3]
    torch.testing.assert_close(layers[-1], z)
    torch.testing.assert_close(taps.head(t0)(z), out)
    torch.testing.assert_close(taps.forward(t0)(x)[0], out)
    W = taps.linear_head_weight(t0)
    spec = decoder_jacobian_spectrum(taps.head(t0), z)
    np.testing.assert_allclose(spec['singular_values'], torch.linalg.svdvals(W).numpy(), rtol=1e-5)
    rep = representation_freedom_report(taps.forward(t0), model, x, head=taps.head(t0))
    assert rep['heldout_teacher_mse'] == 0 and rep['affine_r2'] > 1 - 1e-6


def test_null_space_changes_are_affine_on_constrained_rows():
    # Full-column-rank linear heads and exact null directions: the embedding
    # change on the constrained rows must be an affine function of z0.
    torch.manual_seed(1)
    model = TabularEncoder(6, 8, 3).double().eval()
    taps = TabularTaps(model)
    t0 = taps.theta0
    x = torch.randn(30, 6, dtype=torch.float64)
    G, _ = gauss_newton_matrix(lambda v: taps.forward(v)(x)[0], t0)
    w, V = torch.linalg.eigh(G)
    J, z0 = jacobian(lambda v: taps.layers(v, x)[-1], t0)
    obs = null_space_observability(w, V, 1e-10 * float(w.max()), {'z': (J, z0)})
    assert obs['near_null_dimension'] > 0
    assert obs['z']['non_affine_fraction'] < 1e-6
    assert obs['z']['invisible_fraction'] < 1


def test_driver_helpers():
    from hnc_repr.experiments.projection_audit import preserved_index, walk
    assert preserved_index(5, 'both').tolist() == list(range(10))
    assert preserved_index(5, 'recon').tolist() == list(range(5))
    assert preserved_index(5, 'four').tolist() == list(range(4))
    t0 = torch.zeros(3)
    out = lambda v: v[:1]  # noqa: E731
    saved, summary = walk(t0, out, torch.zeros(1), lambda v: v[1], 'A', solver='exact',
                          gen=torch.Generator().manual_seed(0), checkpoints=(1, 2))
    assert set(saved) == {0, 1, 2} and summary['accepted_fraction'] == 1.0
    assert abs(float(saved[2][0])) < 1e-6 and float(saved[2][1]) > 0
