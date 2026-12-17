import numpy as np
import torch

from hnc_repr import pseudo_tasks as pt
from hnc_repr import task_prior as tp
from hnc_repr.latent_factors import TapNet


def _x(n=300, p=10, seed=0):
    return np.random.default_rng(seed).normal(size=(n, p))


def test_generators_shapes_and_standardisation():
    x = _x()
    rows = np.arange(200)
    for y, k in ((pt.input_columns(x, 4, 0, rows), 4), (pt.input_pcs(x, 3, rows), 3),
                 (pt.random_functions(x, 5, 0, rows), 5), (pt.cluster_indicators(x, 4, 0, rows), 4)):
        assert y.shape == (300, k)
        np.testing.assert_allclose(y[rows].mean(0), 0, atol=1e-8)
    np.testing.assert_allclose(pt.random_functions(x, 5, 0, rows).std(0)[:1] > 0, True)


def test_random_functions_deterministic_and_seeded():
    x = _x()
    a, b = pt.random_functions(x, 3, 1), pt.random_functions(x, 3, 1)
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, pt.random_functions(x, 3, 2))


def test_spectral_view_kernel_is_covariance_power():
    x = _x(n=200, p=6) @ np.random.default_rng(3).normal(size=(6, 6))
    z = tp.standardise(x)
    c = z.T @ z / len(z)
    for power in (0.0, 1.0, 2.0):
        v = pt.spectral_view(x, power, k=6)
        k = v @ v.T
        ref = z @ np.linalg.matrix_power(c, int(power)) @ z.T
        # equal up to an overall scale
        np.testing.assert_allclose(k / np.trace(k), ref / np.trace(ref), atol=1e-8)


def test_masked_column_readouts_recover_redundant_column():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(400, 5))
    x = np.concatenate([base, base[:, :1] + 0.01 * rng.normal(size=(400, 1))], 1).astype(np.float32)
    net = TapNet(6, 32, 2, 4, 'supervised', 1).eval()
    pred, r2 = pt.masked_column_readouts(net, x, [5], np.arange(300))
    assert pred.shape == (400, 1)
    # column 5 duplicates column 0, so it stays predictable when masked
    assert r2[0] > 0.5


def test_residualise_is_orthogonal_to_embedding_on_rows():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(100, 3))
    p = z @ rng.normal(size=(3, 2)) + rng.normal(size=(100, 2))
    rows = np.arange(60)
    r = pt.residualise(p, z, rows)
    np.testing.assert_allclose(z[rows].T @ r[rows], 0, atol=1e-8)
    np.testing.assert_allclose(r[rows].sum(0), 0, atol=1e-8)
