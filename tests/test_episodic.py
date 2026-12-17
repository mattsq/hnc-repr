import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV

from hnc_repr import episodic as ep


def _data(n=40, d=6, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    y = z @ rng.normal(size=d) + 0.5 * rng.normal(size=n) + 3.0
    return z, y


def test_ridge_fit_matches_sklearn():
    z, y = _data()
    w, b = ep.ridge_fit(torch.tensor(z), torch.tensor(y), 2.5)
    m = Ridge(alpha=2.5).fit(z, y)
    assert np.allclose(w.numpy(), m.coef_, atol=1e-8)
    assert np.isclose(float(b), m.intercept_, atol=1e-8)


def test_loo_alpha_matches_ridgecv():
    alphas = np.logspace(-3, 4, 15)
    for seed in range(4):
        z, y = _data(n=24, d=8, seed=seed)
        i = ep.loo_alpha(torch.tensor(z), torch.tensor(y), alphas)
        assert np.isclose(alphas[i], RidgeCV(alphas=alphas).fit(z, y).alpha_)


def test_episode_loss_is_differentiable_and_near_zero_for_easy_task():
    z, y = _data(n=200, d=4)
    zt = torch.tensor(z, requires_grad=True)
    yt = torch.tensor(y)
    loss = ep.episode_loss(zt, yt, torch.arange(32), torch.arange(32, 200), ep.ALPHAS)
    loss.backward()
    assert zt.grad is not None and torch.isfinite(zt.grad).all()
    assert float(loss) < 0.2


def test_task_sampler_standardises_and_mixes():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(500, 3)) * 5 + 2
    for mode in ('base', 'mix', 'mixnl'):
        s = ep.TaskSampler(y, mode, p_base=0.0, seed=1)
        for _ in range(3):
            t = s()
            assert t.shape == (500,)
            assert abs(float(t.mean())) < 1e-4 and abs(float(t.std()) - 1) < 1e-3


def test_episodic_adapter_finds_few_shot_directions():
    # Features: 4 informative directions hidden among 60 noisy ones with larger variance.
    rng = np.random.default_rng(0)
    n = 1500
    u = rng.normal(size=(n, 4))
    h = np.concatenate([u + 0.1 * rng.normal(size=(n, 4)), 3 * rng.normal(size=(n, 60))], 1)
    h = h @ np.linalg.qr(rng.normal(size=(64, 64)))[0]
    tasks = np.tanh(u @ rng.normal(size=(4, 6)))
    target = np.tanh(u @ rng.normal(size=(4, 3)))
    tr, te = np.arange(1000), np.arange(1000, n)
    calls = []

    def val_fn(embed_fn):
        calls.append(1)
        return ep.fewshot_score(embed_fn(h[tr]), tasks[tr], embed_fn(h[te]), tasks[te],
                                sizes=(16,), repeats=5)[16]
    model, info = ep.train_episodic_adapter(h[tr], tasks[tr], 8, mode="mix", steps=300,
                                            tasks_per_step=8, support_sizes=(8, 16),
                                            query=128, lr=1e-2, log_every=100, val_fn=val_fn)
    assert len(calls) == 3 and info['best_step'] in (100, 200, 300)
    z = ep.embed(model, h)
    learned = ep.fewshot_score(z[tr], target[tr], z[te], target[te], sizes=(16,))[16]
    raw = ep.fewshot_score(h[tr], target[tr], h[te], target[te], sizes=(16,))[16]
    assert learned > raw + 0.1


def test_episodic_finetune_runs_on_tapnet():
    from hnc_repr.latent_factors import TapNet
    torch.manual_seed(0)
    x = torch.randn(600, 10)
    y = np.tanh(x[:, :3].numpy() @ np.ones((3, 2)))
    net = TapNet(10, width=16, depth=2, rep=4, kind='supervised', classes=2)
    before = [p.clone() for p in net.parameters()]
    net, info = ep.episodic_finetune(net, x, y, steps=5, tasks_per_step=2, rows_per_step=300,
                                     support_sizes=(8,), query=64)
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    assert info['seconds'] > 0
