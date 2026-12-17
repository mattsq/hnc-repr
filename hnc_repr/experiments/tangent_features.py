"""R6: null-space tangent features (Codex proposal, section 7).

Instead of walking hundreds of HNC steps and keeping whole members, build a
small bank of first-order representation changes ``r_v(x) = J_z(x) v`` at the
anchor, for parameter directions ``v`` in the approximate null space of the
source Jacobian (see :mod:`hnc_repr.tangent_features`), and probe the anchor
plus that bank. Directions (each family is a bank of ``BANK`` unit directions):

* ``rand``          isotropic random (unprojected tangent features),
* ``rand_null``     random, sensitive part removed (null-space tangent features),
* ``rand_row``      random, only the sensitive part (the complement),
* ``lowrank``       rank-one update of every weight matrix (random low-rank adapter),
* ``lowrank_null``  the same, null-projected,
* ``grad_recon``    gradient of the label-free reconstruction objective (cross-fitted
                    ridge R^2 of raw columns residualised on the anchor, one column
                    group per direction; R4's best label-free objective), unprojected,
* ``grad_recon_null``  the same, null-projected (an HNC walk's first step),
* ``grad_aux`` / ``grad_aux_null``  K2 world only: gradient of the readout of the
                    auxiliary factors s2, s3, s4 on the steering rows (labels on the
                    steering rows only; never the probe rows).

Baselines: the anchor ``A``, ``A+raw``, ``A+first`` (anchor's first hidden layer),
``A+rand`` (an untrained encoder of the same family with width matched to the
bank), and references from HNC walks: banks of ``BANK`` walk members (random and
reconstruction-steered), as whole members and as member-minus-anchor differences.

Settings:

* ``k2world``: K2's supervised source anchor A (TapNet 4 x 256, 64-d rep, 4 source
  logits on 1,024 steering rows = 4,096 preserved outputs, ~222k parameters);
  output-space eigendecomposition; tasks s2, s3, s4, s2*s3 on 1,800 probe-pool
  rows. Walk banks come from R4's driver (50 steps).
* real tables (``synthetic``, ``california-housing``, ``abalone``): the small
  round 1-2 VIME anchor (``tabular.pretrain`` 64/16, 300 steps; R5 showed it
  discards information on these tables), preserved output = reconstruction and
  mask heads on 256 clean + 256 corrupted steering rows; parameter-space
  eigendecomposition (~6-7k parameters); 20-step walks.

    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.tangent_features features --workers 4
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.tangent_features probe --workers 4
    python -m hnc_repr.experiments.tangent_features analyze
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .. import labelfree
from ..latent_factors import TASKS, TapNet, flat, readout_score, targets
from ..tangent_features import (Sensitivity, gradient_direction, lowrank_direction,
                                random_direction, tangent_features, unit)

RUNS = Path('runs/r6_tangent')                      # git-ignored
OUT = Path('results/r6_tangent_features')
SEEDS = (0, 1, 2)
TABLES = ('k2world', 'synthetic', 'california-housing', 'abalone')
K2_TASKS = ('s2', 's3', 's4', 's2s3')
K2_POOL = 1800
BANK = 3
# Sensitive = eigenvalue > cutoff * lambda_max. Cutoff 0 removes every direction the
# preserved outputs can see (the exact null space of J_f on the steering rows); it only
# exists when there are more parameters than preserved outputs (the K2 anchor).
CUTOFFS = {'k2world': (1e-2, 1e-4, 1e-6, 0.0), 'table': (1e-2, 1e-4, 1e-6)}
MAIN_CUTOFF = {'k2world': 0.0, 'table': 1e-4}
FAMILIES = ('rand', 'rand_null', 'rand_row', 'lowrank', 'lowrank_null', 'grad_recon',
            'grad_recon_null', 'grad_aux', 'grad_aux_null')
TABLE_STEER = 256
TABLE_WALK = dict(relative_damping=1e-3, precondition='jacobi', cg_steps=50,
                  restore_steps=6, accept='drift')
TABLE_WALK_STEPS = 20
TABLE_WALK_STEP = {'random': 1.0, 'recon_resid': 0.2}   # random needs larger steps to move (R4)
TABLE_WALK_TOL = 1e-2            # times the preserved outputs' held-out variance
BUDGETS = (16, 64, None)
REPEATS = 10


def budget_name(b):
    return 'full' if b is None else f'l{b}'


def _np(t):
    return t.detach().numpy().astype(np.float32)


def directions(theta, sens, cutoff, *, named_shapes, recon_objectives, aux_objectives, seed):
    """{family: [unit directions]} and per-direction diagnostics."""
    gen = torch.Generator().manual_seed(90_000 + seed)
    fam, diag = {}, {}
    rand = [random_direction(theta, gen) for _ in range(BANK)]
    low = [lowrank_direction(named_shapes, gen) for _ in range(BANK)]
    grads = {'recon': [gradient_direction(o, theta) for o in recon_objectives]}
    if aux_objectives:
        grads['aux'] = [gradient_direction(o, theta) for o in aux_objectives]
    base = {'rand': rand, 'lowrank': low, **{f'grad_{k}': v for k, v in grads.items()}}
    for name, vs in base.items():
        fam[name] = vs
        splits = [sens.split(v, cutoff) for v in vs]
        fam[f'{name}_null'] = [unit(r) for _, r in splits]
        if name == 'rand':
            fam['rand_row'] = [unit(s) for s, _ in splits]
        diag[name] = {'sensitive_norm_fraction': [float(s.norm() / v.norm())
                                                  for (s, _), v in zip(splits, vs)]}
    return fam, diag


def _drift_table(fams, jv_steer, jv_hold):
    """First-order source drift |J v|^2/m on steering and held-out rows, per family (mean)."""
    out = {}
    for name, vs in fams.items():
        out[name] = {'steer': float(np.mean([jv_steer(v).square().mean().item() for v in vs])),
                     'heldout': float(np.mean([jv_hold(v).square().mean().item() for v in vs]))}
    return out


def _recon_objectives(rep_steer, x_steer, anchor_z, ridge=1e-3):
    t = labelfree.residualise(labelfree._standardise(x_steer), anchor_z, ridge=ridge)
    groups = np.array_split(np.arange(t.shape[1]), BANK)
    return [(lambda th, g=g: readout_score(rep_steer(th), t[:, g])) for g in groups]


def _cutoff_sweep(sens, theta, seed, rep, x, jv_hold, cutoffs):
    """Random null-projected banks at every cutoff (features and drift)."""
    gen = torch.Generator().manual_seed(90_000 + seed)
    rand = [random_direction(theta, gen) for _ in range(BANK)]
    feats, info = {}, {}
    for c in cutoffs:
        vs = [unit(sens.split(v, c)[1]) for v in rand]
        feats[f'rand_null@{c:g}'] = _np(tangent_features(rep, theta, vs, x))
        info[f'{c:g}'] = {'rank': sens.rank_above(c),
                          'drift_steer': float(np.mean([sens.jv(v).square().mean().item()
                                                        for v in vs])),
                          'drift_heldout': float(np.mean([jv_hold(v).square().mean().item()
                                                          for v in vs]))}
    return feats, info


# ------------------------------------------------------------------ K2 world

def k2_walks_unit(args):
    """R4 walk banks (random, recon_resid) for one seed; reuses R4's driver and its anchors."""
    seed, name, stage, runs = args
    from . import labelfree_objectives as lf
    from .latent_factors import ARCH
    torch.set_num_threads(1)
    lf.anchor_unit((seed, 'A', 'supervised', ARCH['rep'], 1000 * seed, runs))
    return lf.walk_unit((seed, name, stage, runs))


def k2_features(seed, runs, out_dir):
    from .labelfree_objectives import BANKS, SCREEN
    from .latent_factors import ARCH, Seed
    s = Seed(seed, 'supervised')
    model = s.load(runs, 'A', 'supervised')
    theta0, run = flat(model)
    named = [(n, p.shape) for n, p in model.named_parameters()]
    output = lambda t: run(t, s.steer)[0]  # noqa: E731
    rep = lambda t, x: run(t, x)[1]  # noqa: E731
    hold = s.hold[:512]
    jv_hold = lambda v: torch.func.jvp(lambda t: run(t, hold)[0], (theta0,), (v,))[1]  # noqa: E731
    t0 = time.perf_counter()
    sens = Sensitivity(output, theta0, 'kernel')
    sens_seconds = time.perf_counter() - t0
    with torch.no_grad():
        anchor_steer = rep(theta0, s.steer)
    recon = _recon_objectives(lambda th: rep(th, s.steer), s.steer, anchor_steer)
    steer_idx = s.splits['steer']
    aux = [(lambda th, t=targets(s.world['tasks'][k][steer_idx], TASKS[k]):
            readout_score(rep(th, s.steer), t)) for k in ('s2', 's3', 's4')]
    cutoff = MAIN_CUTOFF['k2world']
    t0 = time.perf_counter()
    fams, diag = directions(theta0, sens, cutoff, named_shapes=named, recon_objectives=recon,
                            aux_objectives=aux, seed=seed)
    idx = s.splits['pool'][:K2_POOL]
    x = s.x[idx]
    feats = {f'tan__{k}': _np(tangent_features(rep, theta0, vs, x)) for k, vs in fams.items()}
    sweep, sweep_info = _cutoff_sweep(sens, theta0, seed, rep, x, jv_hold,
                                      CUTOFFS['k2world'])
    feats.update({f'tan__{k}': v for k, v in sweep.items()})
    tangent_seconds = time.perf_counter() - t0
    with torch.no_grad():
        _, z, taps = model(x, return_taps=True)
    feats['anchor'] = _np(z)
    feats['first'] = _np(taps[0])
    feats['raw'] = _np(x)
    torch.manual_seed(seed + 555)
    rnd = TapNet(x.shape[1], ARCH['width'], ARCH['depth'], ARCH['rep'] * BANK, 'vime').eval()
    with torch.no_grad():
        feats['rand_encoder'] = _np(rnd(x)[1])
    # HNC walk references (R4 driver, 50 steps; checkpoint 50 and 10).
    wdir = s.dir(runs) / 'walks'
    for name in ('random', 'recon_resid_bank'):
        members = (SCREEN if name == 'random' else BANKS)[name][1]
        for step in (10, 50):
            zs = []
            for m in range(members):
                th = torch.load(wdir / f'{name}_m{m}_s{step}.pt')
                with torch.no_grad():
                    zs.append(rep(th, x))
            feats[f'walk__{name}@{step}'] = _np(torch.cat(zs, 1))
            feats[f'walkdiff__{name}@{step}'] = _np(torch.cat([zm - z for zm in zs], 1))
    for t in K2_TASKS:
        feats[f'y__{t}'] = np.asarray(s.world['tasks'][t])[idx]
    meta = dict(table='k2world', seed=seed, params=int(theta0.numel()), outputs=sens.outputs,
                cutoff=cutoff, sensitive_rank=sens.rank_above(cutoff),
                spectrum_top=[float(v) for v in sens.lam[:10]],
                spectrum_quantiles={str(q): float(torch.quantile(sens.lam, q))
                                    for q in (0.0, 0.1, 0.5, 0.9, 1.0)},
                rank_at={f'{c:g}': sens.rank_above(c) for c in CUTOFFS['k2world']},
                directions=diag, drift=_drift_table(fams, sens.jv, jv_hold),
                cutoff_sweep=sweep_info, seconds=dict(sensitivity=sens_seconds,
                                                      tangents=tangent_seconds),
                tasks={t: ('classification' if t == 's4' else 'regression') for t in K2_TASKS})
    return feats, meta


# ------------------------------------------------------------------ real tables

def _table_walk_bank(run, theta0, inputs, hold_inputs, objective_fn, seed, members, step_size):
    from ..core import continuation_step
    target = run(theta0, inputs)[0].detach()
    with torch.no_grad():
        hold_target = run(theta0, hold_inputs)[0]
    out_var = float(hold_target.var(0).mean())
    thetas, info = [], []
    for m in range(members):
        gen = torch.Generator().manual_seed(95_000 + 100 * seed + m)
        theta = theta0.clone()
        objective = objective_fn(m)
        t0 = time.perf_counter()
        acc = 0
        for _ in range(TABLE_WALK_STEPS):
            theta, step = continuation_step(theta, lambda t: run(t, inputs)[0], target, objective,
                                            tolerance=TABLE_WALK_TOL * out_var, generator=gen, step_size=step_size,
                                            state={'generator': torch.Generator().manual_seed(
                                                seed + m)}, **TABLE_WALK)
            acc += bool(step['accepted'])
        with torch.no_grad():
            drift = float((run(theta, hold_inputs)[0] - hold_target).square().mean()) / out_var
        thetas.append(theta)
        info.append(dict(accepted=acc, heldout_drift_rel=drift,
                         seconds=time.perf_counter() - t0))
    return thetas, info


def table_features(table, seed):
    from ..tabular import TabularEncoder, corrupt, functional_model
    from ..tabular import pretrain as pretrain_small
    from .strong_anchor import load_task
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool = x[parts[0]]
    steer = x[parts[1]][:TABLE_STEER]
    hold = x[parts[2]][:TABLE_STEER]
    idx = np.concatenate([parts[3], parts[4]])
    xp = x[idx]
    model = pretrain_small(pool, 64, 16, 300, seed, 0.3)
    gen = torch.Generator().manual_seed(30_000 + seed)
    inputs = torch.cat([steer, corrupt(steer, pool, 0.3, gen)[0]])
    hold_inputs = torch.cat([hold, corrupt(hold, pool, 0.3, gen)[0]])
    theta0, run = functional_model(model)
    named = [(n, p.shape) for n, p in model.named_parameters()]
    rep = lambda t, xx: run(t, xx)[1]  # noqa: E731
    output = lambda t: run(t, inputs)[0]  # noqa: E731
    jv_hold = lambda v: torch.func.jvp(lambda t: run(t, hold_inputs)[0], (theta0,), (v,))[1]  # noqa: E731
    t0 = time.perf_counter()
    sens = Sensitivity(output, theta0, 'param')
    sens_seconds = time.perf_counter() - t0
    with torch.no_grad():
        anchor_steer = rep(theta0, steer)
    recon = _recon_objectives(lambda th: rep(th, steer), steer, anchor_steer, ridge=1e-1)
    cutoff = MAIN_CUTOFF['table']
    t0 = time.perf_counter()
    fams, diag = directions(theta0, sens, cutoff, named_shapes=named, recon_objectives=recon,
                            aux_objectives=None, seed=seed)
    feats = {f'tan__{k}': _np(tangent_features(rep, theta0, vs, xp)) for k, vs in fams.items()}
    sweep, sweep_info = _cutoff_sweep(sens, theta0, seed, rep, xp, jv_hold,
                                      CUTOFFS['table'])
    feats.update({f'tan__{k}': v for k, v in sweep.items()})
    tangent_seconds = time.perf_counter() - t0
    with torch.no_grad():
        feats['anchor'] = _np(rep(theta0, xp))
        feats['first'] = _np(model.backbone[1](model.backbone[0](xp)))
        torch.manual_seed(seed + 555)
        rnd = TabularEncoder(xp.shape[1], 64, 16 * BANK).eval()
        feats['rand_encoder'] = _np(rnd(xp)[1])
    feats['raw'] = _np(xp)
    walk_info = {}
    t0 = time.perf_counter()
    for name in ('random', 'recon_resid'):
        if name == 'random':
            obj = lambda m: None  # noqa: E731
        else:
            obj = lambda m: recon[m]  # noqa: E731
        thetas, info = _table_walk_bank(run, theta0, inputs, hold_inputs, obj, seed, BANK,
                                        TABLE_WALK_STEP[name])
        with torch.no_grad():
            zs = [rep(th, xp) for th in thetas]
            z0 = rep(theta0, xp)
        feats[f'walk__{name}'] = _np(torch.cat(zs, 1))
        feats[f'walkdiff__{name}'] = _np(torch.cat([z - z0 for z in zs], 1))
        walk_info[name] = info
    walk_seconds = time.perf_counter() - t0
    feats['y__target'] = np.asarray(task['y'])[idx]
    meta = dict(table=table, seed=seed, params=int(theta0.numel()), outputs=sens.outputs,
                cutoff=cutoff, sensitive_rank=sens.rank_above(cutoff),
                spectrum_top=[float(v) for v in sens.lam[:10]],
                rank_at={f'{c:g}': sens.rank_above(c) for c in CUTOFFS['table']},
                directions=diag, drift=_drift_table(fams, sens.jv, jv_hold),
                cutoff_sweep=sweep_info, walks=walk_info,
                seconds=dict(sensitivity=sens_seconds, tangents=tangent_seconds,
                             walks=walk_seconds),
                tasks={'target': task['task']})
    return feats, meta


def features_unit(args):
    table, seed, runs = args
    path = Path(runs) / 'features' / f'{table}_s{seed}.npz'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    start = time.perf_counter()
    feats, meta = (k2_features(seed, runs, path.parent) if table == 'k2world'
                   else table_features(table, seed))
    meta['seconds']['total'] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1, default=float))
    print(f'features {table} s{seed} {meta["seconds"]["total"]:.0f}s', flush=True)
    return str(path)


# ------------------------------------------------------------------ probing

def feature_sets(f):
    """name -> (blocks, kind). Pairs put the anchor first (anchor-centred weighted readout)."""
    a = f['anchor']
    sets = {'A': ([a], 'single')}
    for k in ('raw', 'first', 'rand_encoder'):
        sets[f'A+{k}'] = ([a, f[k]], 'pair')
    for k in sorted(f):
        if k.startswith(('tan__', 'walk__', 'walkdiff__')):
            sets[f'A+{k}'] = ([a, f[k]], 'pair')
    return sets


def probe_unit(args):
    table, seed, runs, out, task_name = args
    path = Path(out) / 'raw' / f'{table}_s{seed}_{task_name}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    from .anchor_discards import nested_splits, probe_once
    fpath = Path(runs) / 'features' / f'{table}_s{seed}.npz'
    f = dict(np.load(fpath))
    meta = json.loads(fpath.with_suffix('.json').read_text())
    classification = meta['tasks'][task_name] == 'classification'
    y = f[f'y__{task_name}']
    splits = nested_splits(y, classification, seed, REPEATS)
    sc, wt, secs = {}, {}, {}
    for name, (blocks, kind) in feature_sets(f).items():
        s0 = time.perf_counter()
        sc[name], wt[name] = {}, {}
        for b in BUDGETS:
            bn = budget_name(b)
            vals, ws = [], []
            for r, (labelled, te) in enumerate(splits):
                v, w = probe_once('linear', blocks, kind, labelled[bn], te, y, classification,
                                  seed + r, None)
                vals.append(v)
                ws.append(w)
            sc[name][bn], wt[name][bn] = vals, ws
        secs[name] = time.perf_counter() - s0
        print(f'probe {table} s{seed} {task_name} {name} '
              + ' '.join(f'{k}={np.mean(v):.3f}' for k, v in sc[name].items())
              + f' {secs[name]:.0f}s', flush=True)
    result = dict(table=table, seed=seed, task=task_name, scores=sc, weights=wt, seconds=secs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, default=float))
    return str(path)


def probe_jobs(runs, out, tables, seeds):
    jobs = []
    for t in tables:
        for s in seeds:
            tasks = K2_TASKS if t == 'k2world' else ('target',)
            jobs += [(t, s, str(runs), str(out), k) for k in tasks]
    # Classification (slow logistic probes) first.
    return sorted(jobs, key=lambda j: j[4] not in ('s4', 'target'))


def _run(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, jobs))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('walks', 'features', 'probe', 'analyze'))
    p.add_argument('--runs', default=str(RUNS))
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--tables', nargs='+', default=list(TABLES))
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args(argv)
    if a.stage == 'walks':
        from .latent_factors import ARCH, anchor_unit
        _run(anchor_unit, [(s, 'A', 'supervised', ARCH['rep'], 1000 * s, a.runs)
                           for s in a.seeds], a.workers)
        jobs = [(s, n, st, a.runs) for s in a.seeds
                for n, st in (('recon_resid_bank', 2), ('random', 1))]
        _run(k2_walks_unit, jobs, a.workers)
    elif a.stage == 'features':
        _run(features_unit, [(t, s, a.runs) for t in a.tables for s in a.seeds], a.workers)
    elif a.stage == 'probe':
        _run(probe_unit, probe_jobs(a.runs, a.out, a.tables, a.seeds), a.workers)
    else:
        from .tangent_report import analyze
        analyze(a.out, a.runs)


if __name__ == '__main__':
    main()
