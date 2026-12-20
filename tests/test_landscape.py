import torch
from torch.func import jvp

from hnc_repr import landscape as L


def _tiny(objective='vime', arch='mlp', n=600, c=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 64 if arch == 'cnn' else c, generator=g, dtype=torch.float64)
    y = (x[:, 0] > 0).long()
    parts = tuple(torch.arange(n)[s].numpy() for s in
                  (slice(0, 240), slice(240, 360), slice(360, 420), slice(420, 510), slice(510, n)))
    data = L.Data('tiny', 'classification', x, y, 2, parts)
    return L.Spec('tiny', objective, arch), data


def test_models_return_output_and_16d_rep():
    for objective in ('vime', 'sup'):
        for arch in ('mlp', 'cnn'):
            spec, data = _tiny(objective, arch)
            out, z = L.build(spec, data, 0).double()(data.x[:3])
            assert z.shape == (3, L.REP)
            assert out.shape[1] == (2 * data.x.shape[1] if objective == 'vime' else 2)


def test_dense_and_kernel_spectra_agree_and_null_projection_is_null():
    spec, data = _tiny('sup')
    model, _ = L.train(spec, data, 0, steps=50)
    theta, run = L.functional_model(model)
    rows = L.make_rows(spec, data, n=40)
    curv = L.Curvature(run, theta, rows.preserved)          # N = 80 < P: kernel
    assert curv.mode == 'kernel'
    from hnc_repr.core import gauss_newton_matrix
    G, _ = gauss_newton_matrix(lambda t: run(t, rows.preserved)[0], theta)
    w = torch.linalg.eigvalsh(G).flip(0)
    assert torch.allclose(w[:20], curv.eigenvalues[:20], rtol=1e-6, atol=1e-10)
    v = torch.randn(theta.numel(), dtype=torch.float64)
    u = curv.null_project(v, 1e-12)
    ju = jvp(lambda t: run(t, rows.preserved)[0], (theta,), (u,))[1]
    jv = jvp(lambda t: run(t, rows.preserved)[0], (theta,), (v,))[1]
    assert ju.norm() < 1e-6 * jv.norm()
    s = curv.summary()
    assert 0 < s['null_fraction_1e-06'] < 1 and s['rank_1e-07'] <= 80


class _Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(), torch.nn.Linear(8, L.REP))
        self.head = torch.nn.Linear(L.REP, 6)

    def forward(self, x):
        z = self.body(x)
        return self.head(z), z


def test_dense_mode_null_projection():
    torch.manual_seed(0)
    model = _Small().double()
    theta, run = L.functional_model(model)
    x = torch.randn(200, 4, dtype=torch.float64)
    curv = L.Curvature(run, theta, x[:150])                 # N = 900 > P = 278: dense
    assert curv.mode == 'dense'
    v = torch.randn(theta.numel(), dtype=torch.float64)
    u = curv.null_project(v, 1e-12)
    ju = jvp(lambda t: run(t, x[:150])[0], (theta,), (u,))[1]
    assert ju.norm() < 1e-6 * v.norm()
    t = L.tangent_audit(run, curv, x[150:], mu=1e-6, k=8)
    assert 0 <= t['non_affine_fraction_null'] <= 1 and t['null_rep_motion_ratio'] >= 0


def test_walk_and_connectivity_smoke():
    spec, data = _tiny('sup')
    a_model, _ = L.train(spec, data, 0, steps=50)
    b_model, _ = L.train(spec, data, 1, steps=50)
    a, run = L.functional_model(a_model)
    b, _ = L.functional_model(b_model)
    rows = L.make_rows(spec, data, n=40)
    _, rep = L.walk(run, a, rows, objective='residual', steps=3, every=1, classification=True)
    assert len(rep['trace']) == 4 and rep['trace'][0]['cka'] > 0.999
    loss = L.loss_fn(spec, data, rows=100)
    ls = L.interpolation_barrier(run, loss, a, b, points=5)
    assert len(ls) == 5
    s = L.barrier_summary(ls, init_loss=1.0)
    assert s['barrier'] >= 0
    ref = L.reference_pair(run, a, b, rows)
    assert 0 <= ref['cka'] <= 1
