"""K1: exact projection and representation-freedom audit (round 3b).

Questions (plans/round3b-briefs.md, K1):

1. Constraint spectrum: eigenvalues of G = J.T J / n at the anchor and along
   walks; effective constrained rank (eigenvalues above the damping) against
   parameter count.
2. CG accuracy: cosine and relative error of CG 12 / 50 / 200 against the exact
   soft projection, at damping 1e-3, 1e-2 and relative 1e-3 * lambda_max.
3. Survival: ||P g|| / ||g|| for residual, logdet, CKA and random gradients.
4. Observability: how much the near-null eigenspace of G moves the embedding
   and each hidden layer on held-out rows, and how much of that change is
   merely affine in the anchor.
5. Heads: linear-head singular values of anchor and members (head-rank
   collapse), decoder-Jacobian spectra for MLP heads, and whether a collapsed
   head coordinate carries probe-useful information.
6. Reachability: affine and kernel R² of member on anchor for members built
   with an exact projection.

Stages:

* ``small``: the round 1/2 anchor (``tabular.pretrain``, width 64, 300 steps)
  on synthetic and breast-cancer, as a rank sweep over embedding {16, 64} x
  preserved outputs {reconstruction + mask, reconstruction only, 4
  reconstruction columns}. The default cell (16, both) gets the full audit
  with a dense eigendecomposition; the other cells get the spectrum, a Monte
  Carlo observability estimate and the exact walks.
* ``strong``: the F3 stage 2 anchor (``pretrain_strong``, large-table recipe,
  MLP heads) on synthetic, adult and abalone; exact projection by Woodbury on a
  steering-row subsample, and converged CG (relative residual 1e-5) on the
  full steering set.

"Exact" walks use CG run to a relative residual of 1e-5 (up to 1,000 or 3,000
iterations); every checkpoint compares that step direction with the dense
(Cholesky) or Woodbury solve.

Usage:
    python -m hnc_repr.experiments.projection_audit small --workers 4
    python -m hnc_repr.experiments.projection_audit strong --workers 4
    python -m hnc_repr.experiments.projection_audit analyze
"""
import argparse
import gc
import json
import math
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..core import (continuation_step, exact_soft_project, gauss_newton_matrix, lanczos_spectrum,
                    output_kernel, soft_project, woodbury_soft_project)
from ..objectives import linear_cka, logdet_gain, residual_novelty
from ..pretraining import PretrainConfig, pretrain_strong
from ..projection_audit import (TabularTaps, affine_r2, decoder_jacobian_spectrum, effective_rank,
                                jacobian, kernel_r2, non_affine_fraction, null_space_observability,
                                representation_freedom_report)
from ..tabular import corrupt, pretrain
from .strong_anchor import Prober, ci95, load_task

OUT = Path('results/k1_projection_audit')
SMALL_TABLES = ('synthetic', 'breast-cancer')
STRONG_TABLES = ('synthetic', 'adult', 'abalone')
EMBEDDINGS = (16, 64)
PRESERVE = ('both', 'recon', 'four')
DAMPING = 1e-3
REGIMES = {'A': dict(steps=40, step_size=0.1, tolerance=1e-3),   # round 1/2 default, extended
           'B': dict(steps=40, step_size=0.2, tolerance=1e-2)}   # E2's loose, long regime
CHECKPOINTS = (10, 20, 40)
CG_STEPS = (12, 50, 200)
OBS_ROWS = 100            # held-out rows for embedding Jacobians
HIDDEN_ROWS = 48          # held-out rows for hidden-layer Jacobians
MC_DIRECTIONS = 32


# ----------------------------------------------------------------------------- setup

def setup(table, seed, steering_size=256, corruption=0.3):
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:steering_size], x[parts[2]]
    gen = torch.Generator().manual_seed(seed + 42)
    sc, _ = corrupt(steer, pool, corruption, gen)
    hc, _ = corrupt(hold, pool, corruption, gen)
    return dict(task=task, pool=pool, steer=steer, hold=hold, sx=torch.cat([steer, sc]),
                hx=torch.cat([hold, hc]), gen=gen, columns=x.shape[1])


def preserved_index(columns, preserve):
    if preserve == 'both':
        return torch.arange(2 * columns)
    if preserve == 'recon':
        return torch.arange(columns)
    if preserve == 'four':
        return torch.arange(min(4, columns))
    raise ValueError(preserve)


def objectives_at(taps, steer, z0s):
    def emb(t):
        return taps.forward(t)(steer)[1]
    return {'residual': lambda t: residual_novelty(emb(t), z0s),
            'logdet': lambda t: logdet_gain(emb(t), z0s),
            'cka': lambda t: -linear_cka(emb(t), z0s)}


def walk(theta0, output, teacher, objective, regime, *, solver, accept='drift', gen,
         checkpoints=None):
    """Run one walk; return {checkpoint: theta} and a summary of the step logs."""
    checkpoints = checkpoints or CHECKPOINTS
    cfg = REGIMES[regime]
    kw = dict(damping=DAMPING, step_size=cfg['step_size'], tolerance=cfg['tolerance'],
              generator=gen, accept=accept, diagnostics=True)
    if solver == 'exact':
        kw['cg_steps'] = 1000
    elif solver == 'exact3000':
        kw['cg_steps'] = 3000
    else:
        kw['cg_steps'] = int(solver.replace('cg', ''))
    t, logs, saved = theta0.clone(), [], {0: theta0.clone()}
    start = time.perf_counter()
    for s in range(max(checkpoints)):
        obj = None if (s == 0 or objective is None) else objective
        t, info = continuation_step(t, output, teacher, obj, **kw)
        logs.append({k: info.get(k) for k in ('accepted', 'step_size', 'drift', 'backtracks',
                                               'cg_iterations', 'cg_relative_residual',
                                               'objective_decreased')})
        if s + 1 in checkpoints:
            saved[s + 1] = t.clone()
    acc = [l['accepted'] for l in logs]
    res = [l['cg_relative_residual'] for l in logs if l['cg_relative_residual'] is not None]
    summary = dict(accepted_fraction=float(np.mean(acc)), mean_step=float(np.mean([l['step_size'] for l in logs])),
                   mean_cg_residual=float(np.mean(res)) if res else None,
                   max_cg_residual=float(np.max(res)) if res else None,
                   mean_cg_iterations=float(np.mean([l['cg_iterations'] for l in logs if l['cg_iterations']])),
                   objective_decreased=int(sum(bool(l['objective_decreased']) for l in logs)),
                   backtracks=int(sum(l['backtracks'] or 0 for l in logs)),
                   wall_time=time.perf_counter() - start)
    return saved, summary


def cos_err(d, e):
    return dict(cosine=float(d.dot(e) / (d.norm() * e.norm() + 1e-30)),
                relative_error=float((d - e).norm() / (e.norm() + 1e-30)))


def survival_block(G, objectives, theta, d_rows, z0_rows, jz_fn, gen, project=None):
    """||Pg||/||g|| and non-affine share of the first-order embedding change, per objective."""
    out = {}
    project = project or (lambda g: exact_soft_project(G, g, DAMPING))
    for name, fn in list(objectives.items()) + [('random', None)]:
        g = (torch.func.grad(fn)(theta).detach() if fn is not None
             else torch.randn(theta.shape, generator=gen))
        if g.norm() < 1e-12:
            out[name] = None
            continue
        pg = project(g)
        dz_raw = jz_fn(g).reshape(len(d_rows), -1)
        dz_proj = jz_fn(pg).reshape(len(d_rows), -1)
        out[name] = dict(survival=float(pg.norm() / g.norm()),
                         dz_norm_ratio=float(dz_proj.norm() / (dz_raw.norm() + 1e-30)),
                         non_affine_raw=non_affine_fraction(dz_raw, z0_rows)[0],
                         non_affine_projected=non_affine_fraction(dz_proj, z0_rows)[0])
    return out


def jvp_fn(fn, theta):
    return lambda v: torch.func.jvp(fn, (theta,), (v,))[1].detach()


def mc_observability(project, theta, rows_fn_by_name, gen, k=MC_DIRECTIONS):
    """Monte Carlo version of the observability measure from random projected directions."""
    out = {}
    dirs = []
    for _ in range(k):
        g = torch.randn(theta.shape, generator=gen)
        d = project(g)
        dirs.append((g, d))
    for name, (fn, z0) in rows_fn_by_name.items():
        J = jvp_fn(fn, theta)
        raw = torch.stack([J(g) for g, _ in dirs]).reshape(k, len(z0), -1)
        proj = torch.stack([J(d) for _, d in dirs]).reshape(k, len(z0), -1)
        out[name] = dict(
            change_ratio=float(proj.norm() / raw.norm() / np.mean([float(d.norm() / g.norm()) for g, d in dirs])),
            survival=float(np.mean([float(d.norm() / g.norm()) for g, d in dirs])),
            non_affine_raw=non_affine_fraction(raw, z0)[0],
            non_affine_projected=non_affine_fraction(proj, z0)[0])
    return out


def head_info(taps, theta, z_hold):
    w = taps.linear_head_weight(theta)
    if w is not None:
        s = torch.linalg.svdvals(w.double()).numpy()
        out = dict(singular_values=[float(v) for v in s], min_over_max=float(s[-1] / s[0]),
                   **effective_rank(s))
        return out
    return decoder_jacobian_spectrum(taps.head(theta), z_hold)


def collapse_probe(prober, taps, theta, t0, seed):
    """Probe value of the member's weakest head direction (linear heads only)."""
    w = taps.linear_head_weight(theta)
    if w is None:
        return None
    _, s, vt = torch.linalg.svd(w.double())
    v = vt[-1].float()
    run = lambda t, x: taps.forward(t)(x)  # noqa: E731
    za = prober.features(run, t0)
    zm = prober.features(run, theta)
    coord = zm @ v.numpy()[:, None]
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(zm.shape[1], 1))
    r /= np.linalg.norm(r)
    rand = zm @ r
    scale = lambda a: a / (a.std() + 1e-12)  # noqa: E731
    return dict(member_head_min_sv=float(s[-1]),
                novelty_of_coordinate=float(residual_novelty(torch.tensor(coord), torch.tensor(za))),
                anchor=prober.score([za]), anchor_plus_collapsed=prober.score([za, scale(coord)]),
                anchor_plus_random_coordinate=prober.score([za, scale(rand)]),
                anchor_plus_member=prober.score([za, zm]))


# ----------------------------------------------------------------------------- small stage

def small_unit(args):
    table, seed, embedding, preserve, out, mode = args
    suffix = '' if mode == 'full' else '_sweep'
    path = Path(out) / 'small' / f'{table}_e{embedding}_{preserve}_s{seed}{suffix}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    full = mode == 'full'
    start = time.perf_counter()
    d = setup(table, seed)
    gen = d['gen']
    anchor = pretrain(d['pool'], 64, embedding, 300, seed, 0.3)
    taps = TabularTaps(anchor)
    t0 = taps.theta0
    sel = preserved_index(d['columns'], preserve)
    sx, hx, steer, hold = d['sx'], d['hx'], d['steer'], d['hold']
    output = lambda v: taps.forward(v)(sx)[0][:, sel]  # noqa: E731
    chunks = [(lambda v, i=i: taps.forward(v)(sx[i:i + 32])[0][:, sel]) for i in range(0, len(sx), 32)]
    teacher = output(t0).detach()
    with torch.no_grad():
        z0s = taps.forward(t0)(steer)[1]
    objs = objectives_at(taps, steer, z0s)
    if full:
        evals, obs_rows, con_rows = hold, hold[:OBS_ROWS], steer[:OBS_ROWS]
    else:
        # Sweep cells: evaluate on held-out plus pretraining rows (both disjoint from steering),
        # so affine fits with 64 + 1 regressors stay well determined on the smaller table.
        evals = torch.cat([hold, d['pool']])[:600]
        obs_rows, con_rows = evals[:300], steer
    hid_rows = hold[:HIDDEN_ROWS]
    with torch.no_grad():
        z0_obs = taps.forward(t0)(obs_rows)[1]
        z0_con = taps.forward(t0)(con_rows)[1]
    zfn = lambda v: taps.forward(v)(obs_rows)[1]  # noqa: E731
    res = dict(table=table, seed=seed, embedding=embedding, preserve=preserve, mode=mode,
               evaluation_rows=int(len(evals)),
               preserved_outputs=int(len(sel)), steering_rows=int(len(sx)),
               constraints=int(len(sel) * len(sx)), parameters=int(t0.numel()))
    W = taps.linear_head_weight(t0)[sel]            # output order is [reconstruction, mask]
    s = torch.linalg.svdvals(W.double()).numpy()
    res['anchor_preserved_head'] = dict(singular_values=[float(v) for v in s], **effective_rank(s),
                                        embedding_free_dims=int(embedding - (s > 1e-6 * s[0]).sum()))
    res['anchor_head'] = head_info(taps, t0, z0_obs)

    # 1. Spectrum at the anchor.
    G, _ = gauss_newton_matrix(chunks, t0, chunk=1024)
    if full:
        w, V = torch.linalg.eigh(G.double())
    else:
        w, V = torch.linalg.eigvalsh(G.double()), None   # eigenvalues only: memory and time
    lam = float(w.max())
    dampings = {'1e-3': 1e-3, '1e-2': 1e-2, 'rel1e-3': 1e-3 * lam}
    res['spectrum'] = dict(top=[float(v) for v in w[-10:].flip(0)], trace=float(w.sum()),
                           effective_rank={k: int((w > v).sum()) for k, v in dampings.items()},
                           quantiles={q: float(torch.quantile(w, q)) for q in (.5, .9, .99)})

    # 4. Observability at the anchor.
    if full:
        reps = {'embedding_heldout': (jacobian(zfn, t0)[0], z0_obs),
                'embedding_steering': (jacobian(lambda v: taps.forward(v)(con_rows)[1], t0)[0], z0_con)}
        for i in range(len(taps.layers(t0, hid_rows)) - 1):
            J, h0 = jacobian(lambda v, i=i: taps.layers(v, hid_rows)[i], t0)
            reps[f'hidden{i + 1}'] = (J, h0.reshape(len(hid_rows), -1))
        res['observability'] = {k: null_space_observability(w, V, v, reps)
                                for k, v in dampings.items() if k != 'rel1e-3'}
        del reps
    chol = {}

    def proj_exact(Gm, damping):
        # In place to keep peak memory near two copies of G (the 64-wide cells have ~13k parameters).
        L = Gm.double().div_(damping)
        L.diagonal().add_(1.0)
        torch.linalg.cholesky(L, out=L)
        return lambda g: torch.cholesky_solve(g.double()[:, None], L)[:, 0].float()
    chol['anchor'] = proj_exact(G, DAMPING)
    res['mc_observability'] = mc_observability(
        chol['anchor'], t0, {'embedding_heldout': (zfn, z0_obs),
                             'embedding_steering': (lambda v: taps.forward(v)(con_rows)[1], z0_con)}, gen)
    del chol

    # 2. CG accuracy at the anchor (random right-hand side; novelty objectives are stationary there).
    g = torch.randn(t0.shape, generator=gen)
    acc = {}
    for dk, dv in dampings.items():
        e = (exact_soft_project(G, g, dv, (w, V)) if V is not None else proj_exact(G, dv)(g))
        for k in CG_STEPS:
            info = {}
            dcg = soft_project(output, t0, g, dv, k, info=info)
            acc[f'{dk}_cg{k}'] = dict(**cos_err(dcg, e), cg_residual=info['cg_relative_residual'])
    res['cg_accuracy_anchor'] = acc if full else {k: v for k, v in acc.items() if k.startswith('1e-3')}
    del V, G, w, e
    gc.collect()

    # Walks.
    prober = Prober(d['task'], seed)
    run = lambda t, x: taps.forward(t)(x)  # noqa: E731
    za = prober.features(run, t0)
    res['probe_anchor'] = prober.score([za])
    walks = ([('exact', 'A', 'drift', 'residual'), ('cg50', 'A', 'drift', 'residual'),
              ('cg12', 'A', 'drift', 'residual'), ('exact', 'B', 'drift', 'residual'),
              ('cg50', 'B', 'drift', 'residual'), ('cg12', 'B', 'drift', 'residual'),
              ('exact', 'B', 'objective', 'residual'), ('exact', 'B', 'drift', 'random')]
             if full else [('exact', 'A', 'drift', 'residual'), ('exact', 'B', 'drift', 'residual')])
    res['walks'] = {}
    for solver, regime, accept, objective in walks:
        key = f'{solver}_{regime}_{accept}_{objective}'
        g_walk = torch.Generator().manual_seed(seed + 1000)
        saved, summ = walk(t0, output, teacher, objs['residual'] if objective == 'residual' else None,
                           regime, solver=solver, accept=accept, gen=g_walk)
        entry = dict(summary=summ, checkpoints={})
        for c in CHECKPOINTS:
            t = saved[c]
            member = taps.forward(t)
            rep = representation_freedom_report(member, taps.forward(t0), evals, teacher_inputs=hx,
                                                steering_rows=steer, kernel=(c == max(CHECKPOINTS)))
            with torch.no_grad():
                z1 = member(evals)[1]
                rep['steering_teacher_mse'] = float((output(t) - teacher).square().mean())
                rep['heldout_preserved_mse'] = float(
                    (member(hx)[0][:, sel] - taps.forward(t0)(hx)[0][:, sel]).square().mean())
            rep['head'] = head_info(taps, t, z1)
            ps = torch.linalg.svdvals(taps.linear_head_weight(t)[sel].double()).numpy()
            rep['preserved_head'] = dict(singular_values=[float(v) for v in ps],
                                         min_over_max=float(ps[-1] / ps[0]))
            # Embedding change by anchor head singular direction (head-rank collapse signature).
            _, _, vt = torch.linalg.svd(taps.linear_head_weight(t0).double())
            dz = (z1 - taps.forward(t0)(evals)[1].detach()).double() @ vt.T
            e = dz.square().sum(0)
            rep['dz_energy_by_anchor_head_direction'] = [float(v) for v in (e / e.sum())]
            rep['non_affine_steering'] = 1 - affine_r2(member(steer)[1].detach(), z0s)
            entry['checkpoints'][c] = rep
        tfin = saved[max(CHECKPOINTS)]
        entry['probe'] = dict(anchor_plus_member=prober.score([za, prober.features(run, tfin)]))
        if full and objective == 'residual' and regime == 'B' and accept == 'drift':
            entry['collapse_probe'] = collapse_probe(prober, taps, tfin, t0, seed)
        # Solver faithfulness and survival along the exact walks.
        if solver == 'exact' and objective == 'residual' and accept == 'drift':
            cps = CHECKPOINTS if (full and regime == 'B') else (CHECKPOINTS[1],)
            entry['along'] = {}
            for c in cps:
                t = saved[c]
                Gc, _ = gauss_newton_matrix(chunks, t, chunk=1024)
                pr = proj_exact(Gc, DAMPING)
                blk = dict(survival=survival_block(Gc, objs, t, obs_rows, z0_obs, jvp_fn(zfn, t), gen,
                                                   project=pr))
                if full:
                    gr = torch.func.grad(objs['residual'])(t).detach()
                    accs = {}
                    for dk, dv in (('1e-3', 1e-3), ('1e-2', 1e-2)):
                        e = pr(gr) if dv == DAMPING else proj_exact(Gc, dv)(gr)
                        for k in CG_STEPS:
                            info = {}
                            dcg = soft_project(output, t, gr, dv, k, info=info)
                            accs[f'{dk}_cg{k}'] = dict(**cos_err(dcg, e), cg_residual=info['cg_relative_residual'])
                        info = {}
                        dcg = soft_project(output, t, gr, dv, 1000, info=info)
                        accs[f'{dk}_converged'] = dict(**cos_err(dcg, e), cg_residual=info['cg_relative_residual'],
                                                       iterations=info['cg_iterations'])
                    blk['cg_accuracy'] = accs
                    if c == max(CHECKPOINTS):
                        wc = torch.linalg.eigvalsh(Gc.double())
                        blk['spectrum'] = dict(top=[float(v) for v in wc[-10:].flip(0)],
                                               effective_rank={k: int((wc > v).sum()) for k, v in
                                                               (('1e-3', 1e-3), ('1e-2', 1e-2))},
                                               top_eigenvalue=float(wc.max()))
                entry['along'][c] = blk
                del Gc, pr
                gc.collect()
        res['walks'][key] = entry
    res['wall_time'] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return str(path)


# ----------------------------------------------------------------------------- strong stage

def strong_unit(args):
    table, seed, out = args
    path = Path(out) / 'strong' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    start = time.perf_counter()
    d = setup(table, seed)
    gen = d['gen']
    sel = json.loads(Path('results/f3_strong_anchor/stage1/selection.json').read_text())
    cls = 'large' if d['task']['rows'] >= 1000 else 'small'
    cfg = PretrainConfig(**sel[cls]['config'])
    anchor, log = pretrain_strong(d['pool'], cfg, seed=seed)
    taps = TabularTaps(anchor)
    t0 = taps.theta0
    sx, hx, steer, hold = d['sx'], d['hx'], d['steer'], d['hold']
    output = lambda v: taps.forward(v)(sx)[0]  # noqa: E731
    teacher = output(t0).detach()
    with torch.no_grad():
        z0s = taps.forward(t0)(steer)[1]
        z0_obs = taps.forward(t0)(hold[:OBS_ROWS])[1]
    objs = objectives_at(taps, steer, z0s)
    zfn = lambda v: taps.forward(v)(hold[:OBS_ROWS])[1]  # noqa: E731
    cols = d['columns']
    r = max(4, min(64, 3000 // (4 * cols)))
    sub_x = torch.cat([sx[:r], sx[len(steer):len(steer) + r]])
    sub = lambda v: taps.forward(v)(sub_x)[0]  # noqa: E731
    res = dict(table=table, seed=seed, recipe=sel[cls]['recipe'], pretrain_time=log['wall_time'],
               parameters=int(t0.numel()), outputs=int(teacher.shape[1]), steering_rows=int(len(sx)),
               constraints=int(teacher.numel()), subsample_rows=int(len(sub_x)),
               subsample_constraints=int(len(sub_x) * teacher.shape[1]))
    res['anchor_head'] = decoder_jacobian_spectrum(taps.head(t0), z0_obs)

    # Full-operator spectrum (Lanczos) and subsample spectrum (output-space kernel).
    ritz, trace = lanczos_spectrum(output, t0, 80, torch.Generator().manual_seed(seed))
    lam = float(ritz.max())
    res['spectrum_full'] = dict(top=[float(v) for v in ritz[-10:].flip(0)], trace_estimate=trace,
                                mean_eigenvalue=trace / t0.numel())
    dampings = {'1e-3': 1e-3, '1e-2': 1e-2, 'rel1e-3': 1e-3 * lam}

    k_start = time.perf_counter()
    K0 = output_kernel(sub, t0)
    res['kernel_time'] = time.perf_counter() - k_start
    ws = torch.linalg.eigvalsh(K0) / K0.shape[0]
    res['spectrum_subsample'] = dict(top=[float(v) for v in ws[-10:].flip(0)],
                                     effective_rank={k: int((ws > v).sum()) for k, v in dampings.items()},
                                     maximum_rank=int(len(ws)))

    def accuracy(theta, g, K=None):
        out = {}
        K = output_kernel(sub, theta) if K is None else K
        for dk, dv in dampings.items():
            e = woodbury_soft_project(sub, theta, g, dv, kernel=K)
            for k in CG_STEPS:
                info = {}
                out[f'sub_{dk}_cg{k}'] = dict(**cos_err(soft_project(sub, theta, g, dv, k, info=info), e),
                                              cg_residual=info['cg_relative_residual'])
            if dk == 'rel1e-3':
                continue
            info = {}
            conv = soft_project(output, theta, g, dv, 3000, info=info)
            out[f'full_{dk}_converged'] = dict(cg_residual=info['cg_relative_residual'],
                                               iterations=info['cg_iterations'])
            for k in CG_STEPS:
                info = {}
                out[f'full_{dk}_cg{k}'] = dict(**cos_err(soft_project(output, theta, g, dv, k, info=info), conv),
                                               cg_residual=info['cg_relative_residual'])
        return out
    res['cg_accuracy_anchor'] = accuracy(t0, torch.randn(t0.shape, generator=gen), K0)
    conv_proj = lambda theta: (lambda g: soft_project(output, theta, g, DAMPING, 3000))  # noqa: E731
    res['mc_observability'] = mc_observability(conv_proj(t0), t0, {'embedding_heldout': (zfn, z0_obs)},
                                               gen, k=4)

    prober = Prober(d['task'], seed)
    run = lambda t, x: taps.forward(t)(x)  # noqa: E731
    za = prober.features(run, t0)
    res['probe_anchor'] = prober.score([za])
    res['walks'] = {}
    for solver, regime in (('exact3000', 'A'), ('cg50', 'A'), ('exact3000', 'B')):
        key = f'{solver}_{regime}'
        cps = CHECKPOINTS[:2] if regime == 'A' else CHECKPOINTS
        saved, summ = walk(t0, output, teacher, objs['residual'], regime, solver=solver,
                           gen=torch.Generator().manual_seed(seed + 1000), checkpoints=cps)
        entry = dict(summary=summ, checkpoints={})
        for c in cps:
            t = saved[c]
            member = taps.forward(t)
            rep = representation_freedom_report(member, taps.forward(t0), hold, teacher_inputs=hx,
                                                steering_rows=steer, head=taps.head(t),
                                                kernel=(c == max(cps)))
            rep['non_affine_steering'] = 1 - affine_r2(member(steer)[1].detach(), z0s)
            entry['checkpoints'][c] = rep
        entry['probe'] = dict(anchor_plus_member=prober.score([za, prober.features(run, saved[max(cps)])]))
        if key == 'exact3000_A':
            t = saved[CHECKPOINTS[1]]
            entry['along'] = {CHECKPOINTS[1]: dict(cg_accuracy=accuracy(t, torch.func.grad(objs['residual'])(t).detach()),
                                       survival=survival_block(None, objs, t, hold[:OBS_ROWS], z0_obs,
                                                               jvp_fn(zfn, t), gen, project=conv_proj(t)))}
        res['walks'][key] = entry
    res['wall_time'] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return str(path)


# ----------------------------------------------------------------------------- driver

def run_units(fn, units, workers):
    if workers <= 1:
        for u in units:
            print(fn(u), flush=True)
        return
    with Pool(workers, maxtasksperchild=1) as pool:
        for p in pool.imap_unordered(fn, units):
            print(p, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['small', 'strong', 'analyze'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--sweep-seeds', type=int, nargs='+', default=[0, 1, 2],
                   help='seeds for the non-default rank-sweep cells')
    p.add_argument('--tables', nargs='+')
    p.add_argument('--embeddings', type=int, nargs='+', default=list(EMBEDDINGS),
                   help='rank-sweep embeddings to run (default all)')
    p.add_argument('--out', default=str(OUT))
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.stage == 'small':
        tables = a.tables or SMALL_TABLES
        units = [(t, s, 16, 'both', a.out, 'full') for s in a.seeds for t in tables]
        units += [(t, s, e, pr, a.out, 'sweep') for s in a.sweep_seeds for t in tables
                  for e in EMBEDDINGS if e in a.embeddings for pr in PRESERVE]
        # Full audits first, then the largest sweep cells, so the pool drains evenly.
        units.sort(key=lambda u: (u[5] != 'full', -u[2]))
        run_units(small_unit, units, a.workers)
    elif a.stage == 'strong':
        tables = a.tables or STRONG_TABLES
        run_units(strong_unit, [(t, s, a.out) for s in a.seeds for t in tables], a.workers)
    else:
        from .projection_audit_report import analyze
        analyze(Path(a.out))


if __name__ == '__main__':
    main()
