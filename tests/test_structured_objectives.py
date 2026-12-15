import numpy as np
import pytest
import torch
from torch.func import grad

from hnc_repr.structured_objectives import (crossfit_loss, make_pseudo_task_objective, masked_inputs,
                                            pseudo_task_losses, pseudo_task_spec, ridge_fit_predict)
from hnc_repr.tabular import functional_model, pretrain


def test_ridge_matches_sklearn():
    from sklearn.linear_model import Ridge
    g = torch.Generator().manual_seed(0)
    z = torch.randn(50, 4, generator=g, dtype=torch.float64)
    y = z @ torch.tensor([[1.], [-2.], [0.], [.5]], dtype=torch.float64) + 3
    pred = ridge_fit_predict(z, y, z, ridge=1e-2)
    zc = z - z.mean(0)
    lam = 1e-2 * zc.square().sum().item() / 4
    ref = Ridge(alpha=lam).fit(z.numpy(), y.numpy()).predict(z.numpy())
    np.testing.assert_allclose(pred.numpy().ravel(), ref.ravel(), rtol=1e-6, atol=1e-8)


def test_crossfit_loss_separates_signal_from_noise():
    g = torch.Generator().manual_seed(1)
    z = torch.randn(200, 3, generator=g)
    y = z[:, :1] * 2 + .05 * torch.randn(200, 1, generator=g)
    assert crossfit_loss(z, y)[0] < .01
    assert crossfit_loss(torch.randn(200, 3, generator=g), y)[0] > .9


def test_masked_inputs_withhold_target_column():
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1
    mx = masked_inputs(x, [0, 2])
    assert mx.shape == (8, 3)
    assert (mx[:4, 0] == 0).all() and (mx[4:, 2] == 0).all()
    torch.testing.assert_close(mx[:4, 1:], x[:, 1:])
    assert (x != 0).all()  # input untouched


def test_spec_excludes_synthetic_label_columns():
    spec = pseudo_task_spec('synthetic', 20)
    assert not set(range(4)) & set(spec.steering + spec.heldout)
    assert not set(spec.steering) & set(spec.heldout)
    bc = pseudo_task_spec('breast-cancer', 30)
    # whole measurement families are held out: mean/se/worst of a type share a side
    for j in bc.heldout:
        assert all((j % 10) + 10 * g in bc.heldout for g in range(3))
    assert sorted(bc.steering + bc.heldout) == list(range(30))
    with pytest.raises(ValueError):
        pseudo_task_spec('synthetic', 10)


def test_objective_rewards_joint_improvement_and_is_differentiable():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(120, 4, generator=g)
    x[:, 3] = x[:, 0] + x[:, 1] + .05 * torch.randn(120, generator=g)

    # theta scales input columns; features are the scaled inputs (target column masked to 0)
    def run(theta, inp):
        return None, inp * theta
    existing = torch.tensor([1., 0., 0., 0.])   # sees column 0 only
    obj = make_pseudo_task_objective(run, [existing], x, [3])
    useful = torch.tensor([0., 1., 0., 0.])      # adds column 1: joint loss drops
    useless = torch.tensor([0., 0., 1., 0.])     # adds an unrelated column
    assert obj.base_loss.shape == (1,)
    assert float(obj(useful)) > .3
    assert abs(float(obj(useless))) < .02
    gr = grad(obj)(torch.tensor([.1, .5, .5, .1]))
    assert torch.isfinite(gr).all() and gr.norm() > 0


def test_objective_runs_on_tabular_encoder():
    torch.manual_seed(0)
    pool = torch.randn(64, 6)
    t0, run = functional_model(pretrain(pool, 8, 4, 3, 0, .3))
    obj = make_pseudo_task_objective(run, [t0], pool[:40], [1, 3])
    assert torch.isfinite(grad(obj)(t0 + .1 * torch.randn_like(t0))).all()


def test_pseudo_task_losses_shape():
    x = torch.randn(30, 5)
    losses = pseudo_task_losses(lambda m: m, x, [0, 4], folds=3)
    assert losses.shape == (2,)
    # identity features with the target column zeroed cannot predict an independent column
    assert (losses > .8).all()
