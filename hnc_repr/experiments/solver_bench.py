"""E4: continuation solver diagnostics, fixed versus relative damping, Jacobi CG.

Reuses the tabular pilot pieces (data, splits, preprocessing, corruption,
pretraining, functional model) and compares solver settings on identical
anchors, steering rows and random draws, so differences are paired.

Example:
    python -m hnc_repr.experiments.solver_bench --out results/e4_solver/raw
"""
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from ..core import continuation_step
from ..objectives import residual_novelty
from ..probes import probe
from ..tabular import load_data, split_indices, preprocess, corrupt, pretrain, functional_model

FIXED = (1e-4, 1e-3, 1e-2)
RELATIVE = (1e-3, 1e-2, 1e-1)
TIME_KEYS = ('time_gradient', 'time_power', 'time_preconditioner', 'time_jvp', 'time_vjp',
             'time_cg', 'time_restore', 'wall_time')


def settings(fixed=FIXED, relative=RELATIVE):
    out = []
    for pre in (None, 'jacobi'):
        out += [dict(kind='fixed', value=v, precondition=pre) for v in fixed]
        out += [dict(kind='relative', value=v, precondition=pre) for v in relative]
    return out


def label(s):
    return f"{s['kind']}={s['value']:g}" + ('+jacobi' if s['precondition'] else '')


def prepare(dataset, seed, width, embedding, pretrain_steps, steering_size, corruption):
    gen = torch.Generator().manual_seed(seed + 42)
    raw, y = load_data(dataset, None, None, seed)
    parts = split_indices(len(raw), seed)
    x = preprocess(raw, parts[0])
    pool, steer, hold, tr, te = [x[i] for i in parts]
    steer = steer[:steering_size]
    sc, _ = corrupt(steer, pool, corruption, gen)
    hc, _ = corrupt(hold, pool, corruption, gen)
    anchor = pretrain(pool, width, embedding, pretrain_steps, seed, corruption)
    return dict(pool=pool, steer=steer, hold=hold, tr=tr, te=te, ytr=y[parts[3]], yte=y[parts[4]],
                sx=torch.cat([steer, sc]), hx=torch.cat([hold, hc]), anchor=anchor)


def run_setting(data, setting, objective_name, seed, steps, members, step_size, cg_steps,
                tolerance, power_iterations):
    t0, run = functional_model(data['anchor'])
    steer, hold = data['steer'], data['hold']
    teacher = run(t0, data['sx'])[0].detach()
    hold_teacher = run(t0, data['hx'])[0].detach()
    gen = torch.Generator().manual_seed(seed + 1000)
    state = {'generator': torch.Generator().manual_seed(seed + 2000)}
    kwargs = dict(step_size=step_size, cg_steps=cg_steps, tolerance=tolerance, generator=gen,
                  precondition=setting['precondition'], diagnostics=True, state=state,
                  power_iterations=power_iterations)
    if setting['kind'] == 'fixed':
        kwargs['damping'] = setting['value']
    else:
        kwargs['relative_damping'] = setting['value']
    members_t, logs = [t0], []
    for i in range(members):
        existing = torch.cat([run(t, steer)[1].detach() for t in members_t], dim=1)
        objective = lambda t: residual_novelty(run(t, steer)[1], existing)
        t = t0.clone()
        for s in range(steps):
            obj = None if s == 0 or objective_name == 'random' else objective
            t, info = continuation_step(t, lambda v: run(v, data['sx'])[0], teacher, obj, **kwargs)
            info = {k: v for k, v in info.items() if not isinstance(v, torch.Tensor)}
            logs.append(dict(member=i + 1, step=s, **info))
        members_t.append(t)
    with torch.no_grad():
        member_metrics = []
        for i, t in enumerate(members_t[1:], start=1):
            prev_s = torch.cat([run(m, steer)[1] for m in members_t[:i]], dim=1)
            prev_h = torch.cat([run(m, hold)[1] for m in members_t[:i]], dim=1)
            member_metrics.append(dict(
                heldout_teacher_mse=float((run(t, data['hx'])[0] - hold_teacher).square().mean()),
                insample_novelty=float(residual_novelty(run(t, steer)[1], prev_s)),
                heldout_novelty=float(residual_novelty(run(t, hold)[1], prev_h)),
                relative_weight_distance=float((t - t0).norm() / t0.norm())))
        zs = [run(t, data['tr'])[1].numpy() for t in members_t]
        zt = [run(t, data['te'])[1].numpy() for t in members_t]
    acc = probe(zs, zt, data['ytr'], data['yte'], seed=seed)
    summary = dict(
        accepted_rate=float(np.mean([l['accepted'] for l in logs])),
        solver_time=float(sum(l['wall_time'] for l in logs)),
        heldout_teacher_mse=float(np.mean([m['heldout_teacher_mse'] for m in member_metrics])),
        heldout_novelty=float(np.mean([m['heldout_novelty'] for m in member_metrics])),
        insample_novelty=float(np.mean([m['insample_novelty'] for m in member_metrics])),
        relative_weight_distance=float(np.mean([m['relative_weight_distance'] for m in member_metrics])),
        cg_iterations=float(np.mean([l['cg_iterations'] for l in logs])),
        cg_relative_residual=float(np.median([l['cg_relative_residual'] for l in logs])),
        restore_iterations=float(np.mean([l['restore_iterations'] for l in logs])),
        backtracks=float(np.mean([l['backtracks'] for l in logs])),
        projected_cosine=float(np.mean([l['projected_cosine'] for l in logs])),
        damping=float(np.median([l['damping'] for l in logs])),
        ensemble_accuracy=acc,
        **{k: float(sum(l.get(k, 0.0) for l in logs)) for k in TIME_KEYS})
    summary['accepted_per_second'] = sum(l['accepted'] for l in logs) / summary['solver_time']
    tops = [l['top_eigenvalue'] for l in logs if 'top_eigenvalue' in l]
    if tops:
        summary['top_eigenvalue'] = float(np.median(tops))
    return dict(summary=summary, members=member_metrics, steps=logs)


def job(args_dict, dataset, seed, width):
    a = argparse.Namespace(**args_dict)
    torch.set_num_threads(1)
    data = prepare(dataset, seed, width, a.embedding, a.pretrain_steps, a.steering_size, a.corruption)
    with torch.no_grad():
        zs = [data['anchor'](data['tr'])[1].numpy()]; zt = [data['anchor'](data['te'])[1].numpy()]
    anchor_acc = probe(zs, zt, data['ytr'], data['yte'], seed=seed)
    indep = None
    if not a.no_independent:
        iz, it = list(zs), list(zt)
        for i in range(a.members):
            m = pretrain(data['pool'], width, a.embedding, a.pretrain_steps, seed + i + 100, a.corruption)
            with torch.no_grad():
                iz.append(m(data['tr'])[1].numpy()); it.append(m(data['te'])[1].numpy())
        indep = probe(iz, it, data['ytr'], data['yte'], seed=seed)
    # Shared single-thread cost of one Gauss-Newton product, for scale.
    t0, run = functional_model(data['anchor'])
    record = dict(dataset=dataset, seed=seed, width=width, parameters=int(t0.numel()),
                  anchor_accuracy=anchor_acc, independent_ensemble_accuracy=indep, runs={})
    sets = settings(a.fixed, a.relative)
    for objective in a.objectives:
        for s in sets:
            start = time.perf_counter()
            out = run_setting(data, s, objective, seed, a.steps, a.members, a.step_size,
                              a.cg_steps, a.tolerance, a.power_iterations)
            out['summary']['total_time'] = time.perf_counter() - start
            if not a.keep_steps:
                out.pop('steps')
            record['runs'][f'{objective}|{label(s)}'] = out
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', default=['synthetic', 'breast-cancer'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--widths', nargs='+', type=int, default=[64])
    p.add_argument('--objectives', nargs='+', default=['residual', 'random'])
    p.add_argument('--fixed', nargs='+', type=float, default=list(FIXED))
    p.add_argument('--relative', nargs='+', type=float, default=list(RELATIVE))
    p.add_argument('--members', type=int, default=2)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--pretrain-steps', type=int, default=300)
    p.add_argument('--embedding', type=int, default=16)
    p.add_argument('--steering-size', type=int, default=256)
    p.add_argument('--cg-steps', type=int, default=12)
    p.add_argument('--step-size', type=float, default=.1)
    p.add_argument('--tolerance', type=float, default=1e-4)
    p.add_argument('--corruption', type=float, default=.3)
    p.add_argument('--power-iterations', type=int, default=8)
    p.add_argument('--no-independent', action='store_true')
    p.add_argument('--keep-steps', action='store_true', help='Store per-step logs in the JSON')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', required=True, help='Directory for one JSON per dataset/seed/width')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(a.datasets, a.seeds, a.widths))
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(job, vars(a), *g): g for g in grid}
        for f, (d, s, w) in futures.items():
            rec = f.result()
            path = out / f'{d}_w{w}_s{s}.json'
            path.write_text(json.dumps(rec, indent=1))
            print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
