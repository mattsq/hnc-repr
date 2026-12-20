"""L1 driver: loss-landscape geometry of tabular SSL encoders versus small image encoders.

Stages (each resumable; weights in ``runs/l1``, results in ``results/l1_landscape``):

    python -m hnc_repr.experiments.landscape_compare train --workers 4
    python -m hnc_repr.experiments.landscape_compare spectrum
    python -m hnc_repr.experiments.landscape_compare connect --workers 4
    python -m hnc_repr.experiments.landscape_compare walks --workers 4
    python -m hnc_repr.experiments.landscape_compare report

``--only NAME`` (repeatable) restricts any stage to zoo models whose name
contains NAME. See ``hnc_repr/landscape.py`` for what each stage measures.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

from .. import landscape as L

RUNS = Path('runs/l1')
OUT = Path('results/l1_landscape')
SEEDS = (0, 1)
WALKS = ('random', 'cka', 'residual')
MAX_SIDE = 16000  # cap on min(P, N) for exact spectra


def _threads(n):
    torch.set_num_threads(n)
    os.environ['OMP_NUM_THREADS'] = str(n)


def model_path(spec, seed):
    return RUNS / 'models' / f'{spec.slug}__s{seed}.pt'


def load_model(spec, seed, data=None):
    data = data or L.load_data(spec.dataset)
    model = L.build(spec, data, seed).double()
    model.load_state_dict(torch.load(model_path(spec, seed)))
    return model.eval()


def preserved_n(spec, data, P):
    """256 preserved rows unless the exact spectrum would exceed ``MAX_SIDE`` on both sides."""
    per_row = 2 * data.x.shape[1] if spec.objective == 'vime' else data.classes
    n = 256
    while min(P, n * per_row) > MAX_SIDE and n > 16:
        n //= 2
    return n


# ------------------------------------------------------------------ stages

def _train_job(args):
    spec, seed = args
    _threads(1)
    path = model_path(spec, seed)
    if path.exists():
        return spec.name, seed, 'cached'
    data = L.load_data(spec.dataset)
    start = time.perf_counter()
    model, log = L.train(spec, data, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    log['wall_time'] = time.perf_counter() - start
    (path.with_suffix('.json')).write_text(json.dumps(log, default=float, indent=1))
    return spec.name, seed, round(log['wall_time'], 1)


def stage_train(specs, workers):
    jobs = [(s, seed) for s in specs for seed in SEEDS]
    with mp.get_context('spawn').Pool(workers) as pool:
        for r in pool.imap_unordered(_train_job, jobs):
            print('trained', *r, flush=True)


def stage_spectrum(specs, threads):
    _threads(threads)
    for spec in specs:
        path = OUT / 'spectrum' / f'{spec.slug}.json'
        if path.exists():
            print('cached', spec.name)
            continue
        start = time.perf_counter()
        data = L.load_data(spec.dataset)
        model = load_model(spec, 0, data)
        theta, run = L.functional_model(model)
        n = preserved_n(spec, data, theta.numel())
        rows = L.make_rows(spec, data, n=n)
        curv = L.Curvature(run, theta, rows.preserved)
        rep = {'model': spec.name, 'preserved_rows': n, **curv.summary()}
        rep['tangent'] = [L.tangent_audit(run, curv, rows.held, mu=mu) for mu in (1e-6, 1e-3)]
        rep['wall_time'] = time.perf_counter() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rep, indent=1))
        t = rep['tangent'][0]
        print(f"{spec.name}: P={rep['parameters']} N={rep['preserved_outputs']} "
              f"null(1e-6)={rep['null_fraction_1e-06']:.3f} PR={rep['participation_ratio']:.1f} "
              f"null-motion={t['null_rep_motion_ratio']:.3f} non-affine={t['non_affine_fraction_null']:.3f} "
              f"({rep['wall_time']:.0f}s)", flush=True)


def _minibatch_loss(spec, data):
    idx = torch.as_tensor(data.parts[0])
    pool = data.x[idx]

    def f(run, theta, gen):
        b = torch.randint(len(idx), (128,), generator=gen)
        x, y = pool[b], data.y[idx[b]]
        if spec.objective == 'vime':
            xc, mask = L.corrupt(x, pool, L.CORRUPTION, gen)
            return L.vime_loss(run(theta, xc)[0], x, mask)
        return L.sup_loss(run(theta, x)[0], y, data.task)
    return f


def _connect_job(spec):
    _threads(1)
    path = OUT / 'connect' / f'{spec.slug}.json'
    if path.exists():
        return spec.name, 'cached'
    start = time.perf_counter()
    data = L.load_data(spec.dataset)
    a_model, b_model = load_model(spec, 0, data), load_model(spec, 1, data)
    a, run = L.functional_model(a_model)
    b, _ = L.functional_model(b_model)
    init, _ = L.functional_model(L.build(spec, data, 99).double())
    loss = L.loss_fn(spec, data)
    with torch.no_grad():
        init_loss = float(loss(run, init))
    linear = L.barrier_summary(L.interpolation_barrier(run, loss, a, b), init_loss)
    m = L.bezier_path(run, _minibatch_loss(spec, data), a, b)
    bez = L.barrier_summary(L.bezier_losses(run, loss, a, m, b), init_loss)
    rows = L.make_rows(spec, data)
    rep = {'model': spec.name, 'linear': linear, 'bezier': bez,
           'reference': L.reference_pair(run, a, b, rows),
           'wall_time': time.perf_counter() - start}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=1))
    return spec.name, round(linear['relative_barrier'], 3), round(bez['relative_barrier'], 3)


def _walk_job(args):
    spec, kind = args
    _threads(1)
    path = OUT / 'walks' / f'{spec.slug}__{kind}.json'
    if path.exists():
        return spec.name, kind, 'cached'
    start = time.perf_counter()
    data = L.load_data(spec.dataset)
    model = load_model(spec, 0, data)
    theta, run = L.functional_model(model)
    rows = L.make_rows(spec, data)
    _, rep = L.walk(run, theta, rows, objective=kind,
                    classification=spec.objective == 'sup' and data.task == 'classification')
    rep.update(model=spec.name, kind=kind, wall_time=time.perf_counter() - start)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=1))
    last = rep['trace'][-1]
    return spec.name, kind, round(last['weight_change'], 4), round(last['cka'], 3), round(
        last['affine_r2'], 3), round(time.perf_counter() - start)


def stage_pool(job, items, workers):
    with mp.get_context('spawn').Pool(workers) as pool:
        for r in pool.imap_unordered(job, items):
            print(*r, flush=True)


# ------------------------------------------------------------------ report

def _load(sub):
    return {json.loads(p.read_text())['model'] + ('|' + json.loads(p.read_text()).get('kind', '')
            if sub == 'walks' else ''): json.loads(p.read_text())
            for p in sorted((OUT / sub).glob('*.json'))}


def stage_report():
    spec_ = _load('spectrum')
    conn = _load('connect')
    walks = _load('walks')
    lines = []
    lines.append('## Table 1. Curvature spectrum and null space at the anchor (seed 0)\n')
    lines.append('| model | P | preserved outputs N | N / P | lambda_max | participation ratio | '
                 'null fraction 1e-3 | null fraction 1e-6 | null fraction 1e-7 | rank(1e-6) / min(N,P) |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|')
    for s in L.ZOO:
        r = spec_.get(s.name)
        if not r:
            continue
        lines.append(f"| {s.name} | {r['parameters']:,} | {r['preserved_outputs']:,} | "
                     f"{r['constraint_ratio']:.2f} | {r['lambda_max']:.3g} | {r['participation_ratio']:.1f} | "
                     f"{r['null_fraction_0.001']:.3f} | {r['null_fraction_1e-06']:.3f} | "
                     f"{r['null_fraction_1e-07']:.3f} | {r['rank_saturation_1e-06']:.3f} |")
    lines.append('\n## Table 2. What null-space directions do to the 16-d representation (held-out rows)\n')
    lines.append('| model | cutoff | rep motion, null / random | non-affine share, null | '
                 'non-affine share, random | non-affine motion, null / random | non-affine eff. dim (of 64) |')
    lines.append('|---|---|---|---|---|---|---|')
    for s in L.ZOO:
        r = spec_.get(s.name)
        if not r:
            continue
        for t in r['tangent']:
            lines.append(f"| {s.name} | {t['mu']:g} | {t['null_rep_motion_ratio']:.3f} | "
                         f"{t['non_affine_fraction_null']:.3f} | {t['non_affine_fraction_random']:.3f} | "
                         f"{t['non_affine_motion_ratio']:.4f} | {t['non_affine_effective_dim']:.1f} |")
    lines.append('\n## Table 3. Mode connectivity between two seeds (training loss)\n')
    lines.append('| model | endpoint loss | untrained loss | linear barrier (rel.) | Bezier barrier (rel.) | '
                 'seed-to-seed CKA | seed-to-seed affine R2 | seed weight distance |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for s in L.ZOO:
        r = conn.get(s.name)
        if not r:
            continue
        ref = r['reference']
        lines.append(f"| {s.name} | {r['linear']['endpoint_loss']:.4f} | {r['linear']['init_loss']:.4f} | "
                     f"{r['linear']['relative_barrier']:.3f} | {r['bezier']['relative_barrier']:.3f} | "
                     f"{ref['cka']:.3f} | {(ref['affine_r2_b_on_a'] + ref['affine_r2_a_on_b']) / 2:.3f} | "
                     f"{ref['weight_distance']:.3f} |")
    lines.append('\n## Table 4. Null-space walks: 150 steps of 0.2 % of the weight norm, drift tolerance output R2 >= 0.995 on preserved rows\n')
    lines.append('| model | walk | accepted | weight change | held-out output R2 | CKA to anchor | '
                 'affine R2 to anchor | seed-to-seed CKA | weight change when CKA first falls below seed pair |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for s in L.ZOO:
        ref = conn.get(s.name, {}).get('reference', {})
        for kind in WALKS:
            r = walks.get(f'{s.name}|{kind}')
            if not r:
                continue
            last = r['trace'][-1]
            below = next((f"{t['weight_change']:.4f} (step {t['step']})" for t in r['trace']
                          if ref and t['cka'] < ref['cka']), None)
            agree = f" (agree {last['agreement']:.3f})" if 'agreement' in last else ''
            lines.append(f"| {s.name} | {kind} | {last['accepted']} | {last['weight_change']:.4f} | "
                         f"{last['output_r2']:.4f}{agree} | {last['cka']:.3f} | {last['affine_r2']:.3f} | "
                         f"{ref.get('cka', float('nan')):.3f} | {below if below is not None else 'never'} |")
    text = '\n'.join(lines) + '\n'
    (OUT / 'tables.md').write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['train', 'spectrum', 'connect', 'walks', 'report'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--only', action='append', default=[])
    a = p.parse_args()
    specs = [s for s in L.ZOO if not a.only or any(o in s.name for o in a.only)]
    if a.stage == 'train':
        stage_train(specs, a.workers)
    elif a.stage == 'spectrum':
        stage_spectrum(specs, a.workers)
    elif a.stage == 'connect':
        stage_pool(_connect_job, specs, a.workers)
    elif a.stage == 'walks':
        stage_pool(_walk_job, [(s, k) for k in WALKS for s in specs], a.workers)
    else:
        stage_report()


if __name__ == '__main__':
    np.seterr(all='ignore')
    main()
