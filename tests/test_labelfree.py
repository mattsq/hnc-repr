import torch

from hnc_repr import labelfree
from hnc_repr.latent_factors import TapNet, flat


def test_residualise_is_orthogonal_to_predictors():
    g = torch.Generator().manual_seed(0)
    e = torch.randn(200, 5, generator=g)
    t = e @ torch.randn(5, 3, generator=g) + 0.1 * torch.randn(200, 3, generator=g)
    r = labelfree.residualise(t, e, ridge=1e-8)
    assert (labelfree._standardise(e).T @ r).abs().max() < 1e-3
    assert r.square().sum() < 0.05 * (t - t.mean(0)).square().sum()


def test_negentropy_small_for_gaussian_large_for_binary():
    g = torch.Generator().manual_seed(1)
    gauss = torch.randn(4000, 4, generator=g)
    binary = torch.sign(torch.randn(4000, 4, generator=g))
    assert labelfree.negentropy(gauss) < 0.05
    assert labelfree.negentropy(binary) > 10 * labelfree.negentropy(gauss)


def test_correlation_logdet_prefers_decorrelated():
    g = torch.Generator().manual_seed(2)
    a = torch.randn(500, 1, generator=g)
    correlated = a + 0.1 * torch.randn(500, 3, generator=g)
    independent = torch.randn(500, 3, generator=g)
    assert labelfree.correlation_logdet(independent) > labelfree.correlation_logdet(correlated)
    # Conditioning on a fixed block that the new block copies lowers the score.
    assert (labelfree.correlation_logdet(correlated, fixed=a)
            < labelfree.correlation_logdet(independent, fixed=a))


def test_xfit_novelty_zero_for_copy_one_for_independent():
    g = torch.Generator().manual_seed(3)
    e = torch.randn(400, 6, generator=g)
    assert labelfree.xfit_novelty(e @ torch.randn(6, 4, generator=g), e, ridge=1e-4) < 0.01
    assert labelfree.xfit_novelty(torch.randn(400, 4, generator=g), e) > 0.9


def test_every_objective_is_finite_and_differentiable():
    torch.manual_seed(0)
    model = TapNet(6, width=16, depth=2, rep=8)
    theta, run = flat(model)
    x = torch.randn(64, 6)
    with torch.no_grad():
        z0, taps = run(theta, x, return_taps=True)[1:]
    ctx = {'x': x, 'x_aug': x + 0.3 * torch.randn_like(x), 'existing': z0,
           'anchor_tap0': taps[0], 'anchor_width': z0.shape[1], 'seed': 0,
           'oracle_targets': torch.randn(64, 2)}
    assert labelfree.make_objective('random', run, ctx) is None
    for spec in labelfree.LABEL_FREE + ('oracle',):
        f = labelfree.make_objective(spec, run, ctx)
        th = (theta + 0.01 * torch.randn_like(theta)).requires_grad_(True)
        value = f(th)
        (grad,) = torch.autograd.grad(value, th)
        assert torch.isfinite(value), spec
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0, spec


def test_infomax_bank_conditions_on_earlier_members():
    torch.manual_seed(1)
    model = TapNet(6, width=16, depth=2, rep=4)
    theta, run = flat(model)
    x = torch.randn(64, 6)
    with torch.no_grad():
        z0 = run(theta, x)[1]
    member = torch.randn(64, 4)
    ctx = {'x': x, 'x_aug': x, 'existing': torch.cat([z0, member], 1), 'anchor_tap0': z0,
           'anchor_width': 4, 'seed': 0}
    f = labelfree.make_objective('infomax', run, ctx)
    expected = labelfree.correlation_logdet(run(theta, x)[1], member)
    assert torch.allclose(f(theta), expected)
