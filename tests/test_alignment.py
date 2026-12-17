import numpy as np
import torch

from hnc_repr import alignment as al
from hnc_repr.tabular import TabularEncoder, corrupt
from hnc_repr.walks import Diagnostics, WalkConfig, run_walk, split_functional


def test_linear_alignment_matches_explicit_kernel():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(150, 6))
    for y in (al.target_matrix(rng.normal(size=150), 'reg'),
              al.target_matrix(rng.integers(0, 3, size=150), 'clf')):
        assert np.isclose(al.centred_alignment(f, y), al.centred_alignment(y=y, kernel=f @ f.T))


def test_alignment_bounds_and_perfect_case():
    rng = np.random.default_rng(1)
    y = al.target_matrix(rng.normal(size=100), 'reg')
    assert np.isclose(al.centred_alignment(3 * y + 1, y), 1.0)
    a = al.centred_alignment(rng.normal(size=(100, 4)), y)
    assert 0 <= a <= 1


def test_binary_target_is_one_column():
    y = al.target_matrix(np.array([0, 1, 1, 0, 1]), 'clf')
    assert y.shape == (5, 1)
    assert np.isclose(y.mean(), 0)


def test_affine_residual_removes_affine_copies():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 5))
    m = a @ rng.normal(size=(5, 7)) + 2.0
    res, r2 = al.affine_residual(m, a, np.arange(100), np.arange(100, 200))
    assert r2 > 0.999 and np.abs(res).max() < 1e-4


def test_residual_alignment_detects_planted_direction():
    rng = np.random.default_rng(3)
    n = 600
    a = rng.normal(size=(n, 6))
    y = rng.normal(size=n)
    copy = a @ rng.normal(size=(6, 6))
    planted = np.c_[copy, y + 0.2 * rng.normal(size=n)]
    unrelated = np.c_[copy, rng.normal(size=n)]
    ymat = al.target_matrix(y, 'reg')
    hit = al.residual_alignment(planted, a, ymat, splits=2, permutations=50)
    miss = al.residual_alignment(unrelated, a, ymat, splits=2, permutations=50)
    assert hit['resid_z'] > 20 and abs(miss['resid_z']) < 4
    assert hit['resid_rbf_excess'] > miss['resid_rbf_excess']
    # The anchor alone carries none of y.
    assert abs(hit['anchor_z']) < 4


def test_permutation_null_is_centred_on_chance():
    rng = np.random.default_rng(4)
    f = rng.normal(size=(300, 3))
    y = al.target_matrix(rng.normal(size=300), 'reg')
    r = al.permutation_alignment(y, features=f, permutations=300, rng=rng)
    assert abs(r['z']) < 4 and 0 <= r['percentile'] <= 1


def test_run_walk_accepts_custom_objective():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(96, 6, generator=g)
    steer, hold, pool = x[:32], x[32:64], x[64:]
    sc, _ = corrupt(steer, pool, 0.3, g)
    hc, hm = corrupt(hold, pool, 0.3, g)
    model = TabularEncoder(6, 16, 4)
    theta0, encode, _ = split_functional(model)
    diag = Diagnostics(model, theta0, hold, hc, hm)
    calls = []

    def objective(th):
        calls.append(1)
        return encode(th, steer)[:, 0].var()

    cfg = WalkConfig(steps=3, objective='random', checkpoints=(3,), probe_at=(3,))
    res = run_walk(model, steer, torch.cat([steer, sc]), diag, cfg, objective=objective)
    assert res['steps_run'] == 3 and calls


def test_whitened_alignment_ignores_variance_scale():
    rng = np.random.default_rng(5)
    n = 400
    y = rng.normal(size=n)
    weak = np.c_[100 * rng.normal(size=(n, 3)), 0.1 * (y + 0.1 * rng.normal(size=n))]
    ymat = al.target_matrix(y, 'reg')
    assert al.centred_alignment(weak, ymat) < 0.01
    w = al.whiten(weak)
    assert w.shape[1] == 4 and np.allclose(w.T @ w, np.eye(4), atol=1e-8)
    assert al.centred_alignment(w, ymat) > 0.4
