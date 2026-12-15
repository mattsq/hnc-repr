"""E5 / H3: masked-column pseudo-task steering versus generic novelty.

For each dataset and seed this driver pretrains one anchor and an independent
ensemble, then grows HNC banks with each steering objective (pseudotask,
residual, cka, random) at the same drift tolerance. Members are grown
sequentially, so the first two members of a four-member bank are exactly the
two-member bank; both prefixes are evaluated from one run.

Reported per bank: downstream probe accuracy at 64 labels (averaged over label
draws) and full labels, masked-column pseudo-task loss on steering and on
held-out column families (cross-fitted ridge on rows never used for
pretraining or steering), held-out teacher drift and wall time.

    python -m hnc_repr.experiments.h3_pseudotask --out results/e5_h3_structured
    python -m hnc_repr.experiments.h3_pseudotask --summarize results/e5_h3_structured
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from ..core import continuation_step
from ..objectives import linear_cka, residual_novelty
from ..probes import probe
from ..structured_objectives import (make_pseudo_task_objective, pseudo_task_losses,
                                     pseudo_task_spec)
from ..tabular import corrupt, functional_model, load_data, preprocess, pretrain, split_indices

OBJECTIVES = ('pseudotask', 'residual', 'cka', 'random')
DEFAULTS = dict(width=64, embedding=16, pretrain_steps=300, steering_size=256, cg_steps=12,
                damping=1e-3, step_size=.1, corruption=.3, probe_c=1., steps=10, members=4,
                ridge=1e-2, label_budget=64, label_draws=5, eval_folds=5)


def label_subsets(y, budget, draws, seed):
    """Random label subsets of size ``budget`` that contain every class."""
    rng = np.random.default_rng(seed + 7919)
    classes = np.unique(y)
    out = []
    while len(out) < draws:
        if budget >= len(y):
            out.append(np.arange(len(y)))
            continue
        idx = rng.choice(len(y), budget, replace=False)
        if set(np.unique(y[idx])) == set(classes):
            out.append(np.sort(idx))
    return out


def grow_bank(objective_name, run, t0, sx, teacher, steer, steer_clean, spec, cfg, gen):
    members, logs = [t0], []
    for i in range(cfg['members']):
        start = time.perf_counter()
        if objective_name == 'pseudotask':
            objective = make_pseudo_task_objective(run, members, steer_clean, spec.steering, cfg['ridge'])
        else:
            blocks = [run(t, steer)[1].detach() for t in members]
            existing = torch.cat(blocks, dim=1)

            def objective(t, blocks=blocks, existing=existing):
                z = run(t, steer)[1]
                if objective_name == 'cka':
                    return -torch.stack([linear_cka(z, b) for b in blocks]).mean()
                return residual_novelty(z, existing)
        t = t0.clone()
        for s in range(cfg['steps']):
            # As in the pilot, the first step from the anchor is undirected.
            obj = None if s == 0 or objective_name == 'random' else objective
            t, info = continuation_step(t, lambda v: run(v, sx)[0], teacher, obj,
                                        damping=cfg['damping'], step_size=cfg['step_size'],
                                        cg_steps=cfg['cg_steps'], tolerance=cfg['tolerance'],
                                        generator=gen)
            logs.append(dict(member=i + 1, step=s, **info))
        members.append(t)
        logs.append(dict(member=i + 1, wall_time=time.perf_counter() - start))
    return members, logs


def evaluate_bank(thetas, run, data, cfg, seed):
    tr, te, ytr, yte, evx, hx, hold_teacher, spec, subsets = (
        data[k] for k in ('tr', 'te', 'ytr', 'yte', 'evx', 'hx', 'hold_teacher', 'spec', 'subsets'))
    with torch.no_grad():
        zs = [run(t, tr)[1].numpy() for t in thetas]
        zt = [run(t, te)[1].numpy() for t in thetas]
        full = probe(zs, zt, ytr, yte, c=cfg['probe_c'], seed=seed)
        low = np.mean([probe([z[idx] for z in zs], zt, ytr[idx], yte, c=cfg['probe_c'], seed=seed)
                       for idx in subsets])

        def feats(mx):
            return torch.cat([run(t, mx)[1] for t in thetas], dim=1)
        held = pseudo_task_losses(feats, evx, spec.heldout, cfg['ridge'], cfg['eval_folds'])
        steer = pseudo_task_losses(feats, evx, spec.steering, cfg['ridge'], cfg['eval_folds'])
        drift = [float((run(t, hx)[0] - hold_teacher).square().mean()) for t in thetas[1:]]
    return dict(probe_full=full, probe_low=float(low), pseudo_heldout=float(held.mean()),
                pseudo_steering=float(steer.mean()),
                pseudo_heldout_per_column=held.tolist(),
                heldout_drift_max=max(drift) if drift else 0., heldout_drift_mean=float(np.mean(drift)) if drift else 0.)


def run_job(job):
    dataset, seed, tolerances, cfg, out = job
    torch.set_num_threads(1)
    raw, y = load_data(dataset, None, None, seed)
    parts = split_indices(len(raw), seed)
    x = preprocess(raw, parts[0])
    pool, steer, hold, tr, te = [x[idx] for idx in parts]
    ytr, yte = y[parts[3]], y[parts[4]]
    spec = pseudo_task_spec(dataset, x.shape[1])
    steer = steer[:cfg['steering_size']]
    gen = torch.Generator().manual_seed(seed + 42)
    sc, _ = corrupt(steer, pool, cfg['corruption'], gen)
    hc, _ = corrupt(hold, pool, cfg['corruption'], gen)
    sx, hx = torch.cat([steer, sc]), torch.cat([hold, hc])
    anchor = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'], seed, cfg['corruption'])
    t0, run = functional_model(anchor)
    teacher, hold_teacher = run(t0, sx)[0].detach(), run(t0, hx)[0].detach()
    # Pseudo-task evaluation rows: never used for pretraining or steering. Only
    # their features are used (no downstream labels).
    evx = torch.cat([hold, tr, te])
    data = dict(tr=tr, te=te, ytr=ytr, yte=yte, evx=evx, hx=hx, hold_teacher=hold_teacher, spec=spec,
                subsets=label_subsets(ytr, cfg['label_budget'], cfg['label_draws'], seed))
    result = dict(dataset=dataset, seed=seed, config=cfg, spec=vars(spec),
                  split_sizes=[len(p) for p in parts], rows={})
    with torch.no_grad():
        result['rows']['raw'] = dict(
            probe_full=probe([tr.numpy()], [te.numpy()], ytr, yte, c=cfg['probe_c'], seed=seed),
            probe_low=float(np.mean([probe([tr.numpy()[i]], [te.numpy()], ytr[i], yte, c=cfg['probe_c'], seed=seed)
                                     for i in data['subsets']])))
    result['rows']['anchor'] = evaluate_bank([t0], run, data, cfg, seed)
    # Control: exact copies of the anchor at the bank's size. probes.probe scales
    # each block separately with a fixed C, so duplication alone changes accuracy.
    for k in (2, 4):
        row = evaluate_bank([t0] * (k + 1), run, data, cfg, seed)
        row.pop('heldout_drift_max'); row.pop('heldout_drift_mean')
        result['rows'][f'duplicate/m{k}'] = row
    start = time.perf_counter()
    independent = [t0]
    for i in range(cfg['members']):
        m = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'], seed + i + 100, cfg['corruption'])
        independent.append(functional_model(m)[0])
    ind_time = time.perf_counter() - start
    for k in (2, 4):
        row = evaluate_bank(independent[:k + 1], run, data, cfg, seed)
        row.pop('heldout_drift_max'); row.pop('heldout_drift_mean')
        row['wall_time'] = ind_time * k / cfg['members']
        result['rows'][f'independent/m{k}'] = row
    for tol in tolerances:
        for name in OBJECTIVES:
            c = dict(cfg, tolerance=tol)
            g = torch.Generator().manual_seed(seed + 1000)
            members, logs = grow_bank(name, run, t0, sx, teacher, steer, steer, spec, c, g)
            for k in (2, 4):
                row = evaluate_bank(members[:k + 1], run, data, c, seed)
                steps = [l for l in logs if 'accepted' in l and l['member'] <= k]
                row['accept_rate'] = float(np.mean([l['accepted'] for l in steps]))
                row['wall_time'] = sum(l['wall_time'] for l in logs if 'wall_time' in l and l['member'] <= k)
                row['relative_weight_distance'] = float(np.mean([float((t - t0).norm() / t0.norm())
                                                                 for t in members[1:k + 1]]))
                result['rows'][f'{name}/tol{tol:g}/m{k}'] = row
            print(f'{dataset} seed {seed} tol {tol:g} {name}: '
                  f"full {result['rows'][f'{name}/tol{tol:g}/m4']['probe_full']:.3f} "
                  f"held {result['rows'][f'{name}/tol{tol:g}/m4']['pseudo_heldout']:.3f}", flush=True)
    path = Path(out) / 'raw' / f'{dataset}_seed{seed}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    half = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def summarize(out):
    files = sorted((Path(out) / 'raw').glob('*.json'))
    runs = [json.loads(f.read_text()) for f in files]
    summary = {}
    for dataset in sorted({r['dataset'] for r in runs}):
        rs = sorted([r for r in runs if r['dataset'] == dataset], key=lambda r: r['seed'])
        keys = rs[0]['rows'].keys()
        metrics = ('probe_low', 'probe_full', 'pseudo_heldout', 'pseudo_steering',
                   'heldout_drift_max', 'accept_rate', 'wall_time')
        means = {k: {m: float(np.mean([r['rows'][k][m] for r in rs])) for m in metrics
                     if m in rs[0]['rows'][k]} for k in keys}
        diffs = {}
        for k in keys:
            if not k.startswith('pseudotask/'):
                continue
            _, tol, mk = k.split('/')
            refs = {'residual': f'residual/{tol}/{mk}', 'cka': f'cka/{tol}/{mk}',
                    'random': f'random/{tol}/{mk}', 'anchor': 'anchor',
                    'independent': f'independent/{mk}'}
            for ref, rk in refs.items():
                for m in ('probe_low', 'probe_full', 'pseudo_heldout', 'pseudo_steering'):
                    diffs[f'{k} - {ref} : {m}'] = paired([r['rows'][k][m] for r in rs],
                                                          [r['rows'][rk][m] for r in rs])
        for k in keys:  # every bank against the anchor and the size-matched duplicated anchor
            if k in ('raw', 'anchor'):
                continue
            dup = f'duplicate/{k.split("/")[-1]}'
            for m in ('probe_low', 'probe_full', 'pseudo_heldout'):
                diffs[f'{k} - anchor : {m}'] = paired([r['rows'][k][m] for r in rs],
                                                       [r['rows']['anchor'][m] for r in rs])
                if dup in rs[0]['rows'] and not k.startswith('duplicate/'):
                    diffs[f'{k} - duplicate : {m}'] = paired([r['rows'][k][m] for r in rs],
                                                              [r['rows'][dup][m] for r in rs])
        summary[dataset] = dict(seeds=[r['seed'] for r in rs], means=means, paired=diffs)
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='results/e5_h3_structured')
    p.add_argument('--datasets', nargs='+', default=['synthetic', 'breast-cancer'])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--tolerances', nargs='+', type=float, default=[1e-4])
    p.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    p.add_argument('--step-size', type=float, default=DEFAULTS['step_size'])
    p.add_argument('--cg-steps', type=int, default=DEFAULTS['cg_steps'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--summarize', action='store_true', help='Only aggregate existing raw JSON')
    args = p.parse_args()
    if not args.summarize:
        cfg = dict(DEFAULTS, steps=args.steps, step_size=args.step_size, cg_steps=args.cg_steps)
        jobs = [(d, s, args.tolerances, cfg, args.out) for d in args.datasets for s in args.seeds]
        with Pool(min(args.workers, len(jobs))) as pool:
            for path in pool.imap_unordered(run_job, jobs):
                print('wrote', path, flush=True)
    summarize(args.out)


if __name__ == '__main__':
    main()


def markdown_tables(summary, metrics=('probe_low', 'probe_full', 'pseudo_heldout', 'pseudo_steering')):
    """Paired-difference tables (mean [95% CI]) for the report."""
    lines = []
    fmt = lambda t: f'{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]'
    for dataset, s in summary.items():
        lines.append(f'\n#### {dataset} (seeds {s["seeds"][0]}-{s["seeds"][-1]}, n={len(s["seeds"])})\n')
        lines.append('| bank | ' + ' | '.join(metrics) + ' | held-out drift (max) | accept | wall s |')
        lines.append('|' + '---|' * (len(metrics) + 4))
        for k, m in s['means'].items():
            vals = ' | '.join(f'{m[x]:.4f}' if x in m else '' for x in metrics)
            extra = ' | '.join(f'{m[x]:.2g}' if x in m else '' for x in ('heldout_drift_max', 'accept_rate', 'wall_time'))
            lines.append(f'| {k} | {vals} | {extra} |')
        lines.append('\nPaired differences, pseudotask minus reference (negative is better for pseudo-task losses, positive is better for probes):\n')
        lines.append('| comparison | ' + ' | '.join(metrics) + ' |')
        lines.append('|' + '---|' * (len(metrics) + 1))
        rows = sorted({k.split(' : ')[0] for k in s['paired']
                       if k.startswith('pseudotask/') and ' - duplicate' not in k})
        for r in rows:
            lines.append(f'| {r} | ' + ' | '.join(fmt(s['paired'][f'{r} : {x}']) for x in metrics) + ' |')
        lines.append('\nEvery bank minus anchor:\n')
        lines.append('| bank | probe_low | probe_full | pseudo_heldout |')
        lines.append('|---|---|---|---|')
        for k in s['means']:
            if k in ('raw', 'anchor'):
                continue
            lines.append(f'| {k} | ' + ' | '.join(fmt(s['paired'][f'{k} - anchor : {x}'])
                                                   for x in ('probe_low', 'probe_full', 'pseudo_heldout')) + ' |')
        lines.append('\nEvery bank minus the duplicated anchor of the same size (anchor repeated 3 or 5 times):\n')
        lines.append('| bank | probe_low | probe_full | pseudo_heldout |')
        lines.append('|---|---|---|---|')
        for k in s['means']:
            if f'{k} - duplicate : probe_low' in s['paired']:
                lines.append(f'| {k} | ' + ' | '.join(fmt(s['paired'][f'{k} - duplicate : {x}'])
                                                       for x in ('probe_low', 'probe_full', 'pseudo_heldout')) + ' |')
    return '\n'.join(lines)
