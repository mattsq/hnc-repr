import numpy as np

from hnc_repr.experiments.latent_recovery_audit import compact_views, matched_correlations


def test_axis_matching_uses_calibration_permutation_and_signs():
    rng = np.random.default_rng(1)
    train, test = rng.normal(size=(2, 100, 3))
    coords = [2, 0, 1]
    signs = np.array([-1, 1, -1])
    np.testing.assert_allclose(
        matched_correlations(train[:, coords] * signs, train, test[:, coords] * signs, test),
        1.0, atol=1e-5,
    )
    shifted = matched_correlations(
        train[:, coords] * signs, train, -test[:, coords] * signs, test,
    )
    np.testing.assert_allclose(shifted, -1.0, atol=1e-5)


def test_pca_and_ica_span_the_same_coordinates_at_each_width():
    rng = np.random.default_rng(2)
    x = rng.laplace(size=(400, 18))
    h = rng.normal(size=(400, 20))
    views, _ = compact_views(x[:350], x[350:], h[:350], h[350:], seed=2)
    for width in (8, 16):
        pca, ica = views[f'raw_pca_{width}'], views[f'raw_ica_{width}']
        augmented = np.column_stack([np.ones(len(pca)), pca])
        transform = np.linalg.lstsq(augmented, ica, rcond=None)[0]
        np.testing.assert_allclose(augmented @ transform, ica, atol=1e-9)
