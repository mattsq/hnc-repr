"""K3: wide residual encoders with narrow SSL outputs, probed at every layer.

Stage 1 (anchor quality, no HNC). For each table and seed, pretrain one
``ssl_anchors.SSLEncoder`` per objective (VIME, VICReg, Barlow Twins, SCARF)
and learning rate, plus the untrained random encoder of the same
architecture, and probe each block's tap and all taps concatenated, next to
the raw linear probe and raw + anchor. The recipe of each objective (its
learning rate) is selected from SSL validation loss only, by mean rank within
(table, seed), as F3 did; downstream labels never enter the choice.

Stage 2 (limited HNC). For the selected VICReg and VIME anchors, build
residual and logdet banks of 2 and 4 members by null-space continuation with
``accept='drift'`` and a converged projection, steering on the last tap, and
probe each tap of the bank against the control set (anchor, raw, raw + anchor,
duplicated anchor, independent ensemble, a single wider anchor, a random-walk
bank, the random encoder floor and the anchor's concatenated taps).

Probes follow protocol v2 (``strong_anchor.Prober``: 10 paired 50/50 resplits,
full and 64 labels; tuned logistic or clipped tuned ridge).

Usage:
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.ssl_anchors stage1 --workers 4
    python -m hnc_repr.experiments.ssl_anchors select
    python -m hnc_repr.experiments.ssl_anchors analyze1
"""
import argparse
import json
import os
import time
import warnings
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..pretraining import PretrainConfig
from ..ssl_anchors import SSLConfig, effective_rank, pretrain_ssl
from .strong_anchor import Prober, ci95, fmt, load_task

OUT = Path('results/k3_ssl_anchors')
MODELS = Path('runs/k3_ssl_anchors/models')        # git-ignored; selected anchors for stage 2
STAGE1_TABLES = ('synthetic', 'adult', 'california-housing', 'digits', 'abalone')
STAGE1_SEEDS = (0, 1, 2)
TRAINED = ('vime', 'vicreg', 'barlow', 'scarf')
LRS = (1e-3, 3e-4)
MAX_STEPS = 10000


def recipe_key(objective, lr):
    return f'{objective}_lr{lr:g}'


def pretrain_config(seed, lr, steps=MAX_STEPS):
    return PretrainConfig(steps=steps, lr=lr, seed=seed)


@torch.no_grad()
def tap_features(model, x):
    """Per-tap feature matrices (list of numpy arrays) for rows ``x``."""
    z = model(x)[1]
    return [z[:, s].numpy() for s in model.tap_slices]


def feature_sets(taps):
    """Named probe inputs from per-tap features: each tap and all taps concatenated."""
    out = {f'tap{k + 1}': [t] for k, t in enumerate(taps)}
    out['all'] = [np.concatenate(taps, axis=1)]
    return out


def spectrum(taps):
    return {f'tap{k + 1}': effective_rank(t) for k, t in enumerate(taps)}


# ------------------------------------------------------------------ stage 1

def stage1_unit(args):
    table, seed, out, steps = args
    path = Path(out) / 'stage1' / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    pool = task['x'][task['parts'][0]]
    prober = Prober(task, seed)
    raw = prober.x.numpy()
    result = dict(table=table, seed=seed, task=task['task'], rows=task['rows'],
                  columns=int(task['x'].shape[1]), pretrain_rows=int(len(pool)),
                  probe_pool=int(len(prober.y)), raw=prober.score([raw]), recipes={})
    recipes = [(o, lr) for o in TRAINED for lr in LRS] + [('random', None)]
    for objective, lr in recipes:
        key = 'random' if objective == 'random' else recipe_key(objective, lr)
        model, log = pretrain_ssl(pool, SSLConfig(objective=objective),
                                  pretrain_config(seed, lr or 1e-3, steps))
        log.pop('history')
        if MODELS:
            mp = Path(MODELS) / f'{table}_s{seed}_{key}.pt'
            mp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), mp)
        taps = tap_features(model, prober.x)
        sets = feature_sets(taps)
        t = time.perf_counter()
        probe = {name: prober.score(blocks) for name, blocks in sets.items()}
        probe['raw+tap4'] = prober.score([raw, taps[-1]])
        probe['raw+all'] = prober.score([raw, sets['all'][0]])
        result['recipes'][key] = dict(objective=objective, lr=lr, log=log, probe=probe,
                                      effective_rank=spectrum(taps),
                                      probe_time=time.perf_counter() - t)
        print(f'stage1 {table} s{seed} {key} val={log["val"]} best={log["best_step"]} '
              f'{log["wall_time"]:.0f}s', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'stage1 {table} s{seed} done', flush=True)
    return str(path)


def _load(out, stage):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / stage / 'raw').glob('*.json'))]


def select_recipes(out=OUT):
    """Per objective, the learning rate with the best mean rank of SSL validation loss.

    Ranks are within (table, seed); ties go to the larger learning rate (the
    first in ``LRS``). Only SSL validation rows of the pretraining partition
    are used.
    """
    units = _load(out, 'stage1')
    chosen = {}
    for objective in TRAINED:
        ranks = {lr: [] for lr in LRS}
        for u in units:
            vals = np.array([u['recipes'][recipe_key(objective, lr)]['log']['val'] for lr in LRS])
            for lr, r in zip(LRS, vals.argsort().argsort() + 1):
                ranks[lr].append(int(r))
        best = min(LRS, key=lambda lr: (np.mean(ranks[lr]), LRS.index(lr)))
        chosen[objective] = dict(recipe=recipe_key(objective, best), lr=best,
                                 mean_rank={recipe_key(objective, lr): float(np.mean(v))
                                            for lr, v in ranks.items()})
    chosen['random'] = dict(recipe='random', lr=None)
    path = Path(out) / 'stage1' / 'selection.json'
    path.write_text(json.dumps(chosen, indent=1))
    return chosen


def analyze_stage1(out=OUT):
    """Per objective and table: each tap and all taps against raw and the random floor."""
    units = _load(out, 'stage1')
    sel = json.loads((Path(out) / 'stage1' / 'selection.json').read_text())
    sets = ('tap1', 'tap2', 'tap3', 'tap4', 'all', 'raw+tap4', 'raw+all')
    tables = [t for t in STAGE1_TABLES if any(u['table'] == t for u in units)]
    summary, md = {}, []
    for budget in ('full', 'l64'):
        md += [f'\n### {budget} labels: mean score (accuracy or R²), and paired difference against raw '
               'and against the random encoder (same feature set), 95 % t-interval over seeds, in points\n',
               '| table | objective | raw | ' + ' | '.join(sets) + ' | best tap − raw | best tap − random '
               '| all − raw | all − random |', '|' + '---|' * (len(sets) + 7)]
        for table in tables:
            us = sorted((u for u in units if u['table'] == table), key=lambda u: u['seed'])
            raw = np.array([u['raw'][budget] for u in us])
            for objective in TRAINED + ('random',):
                key = sel[objective]['recipe']
                score = {s: np.array([u['recipes'][key]['probe'][s][budget] for u in us]) for s in sets}
                floor = {s: np.array([u['recipes']['random']['probe'][s][budget] for u in us]) for s in sets}
                taps = ('tap1', 'tap2', 'tap3', 'tap4')
                best = max(taps, key=lambda s: score[s].mean())
                row = dict(scores={s: float(v.mean()) for s, v in score.items()}, raw=float(raw.mean()),
                           best_tap=best,
                           best_minus_raw=ci95(score[best] - raw),
                           best_minus_random=ci95(score[best] - floor[best]),
                           all_minus_raw=ci95(score['all'] - raw),
                           all_minus_random=ci95(score['all'] - floor['all']),
                           per_tap_minus_raw={s: ci95(score[s] - raw) for s in sets},
                           per_tap_minus_random={s: ci95(score[s] - floor[s]) for s in sets})
                summary.setdefault(budget, {}).setdefault(table, {})[objective] = row
                cells = ' | '.join(f'{score[s].mean():.3f}' for s in sets)
                rnd = '—' if objective == 'random' else fmt(row['best_minus_random'])
                rnd_all = '—' if objective == 'random' else fmt(row['all_minus_random'])
                md.append(f'| {table} | {objective} | {raw.mean():.3f} | {cells} | {best}: '
                          f'{fmt(row["best_minus_raw"])} | {rnd} | {fmt(row["all_minus_raw"])} | {rnd_all} |')
    # Counts: tables where the anchor (best tap, chosen per table after the fact, and the
    # last tap, fixed in advance) beats raw and the random floor.
    counts = {}
    for budget in ('full', 'l64'):
        for objective in TRAINED:
            c = dict(best_tap_above_raw=0, last_tap_above_raw=0, all_above_raw=0,
                     best_tap_above_random=0, last_tap_above_random=0, all_above_random=0,
                     best_tap_ci_above_raw=0, all_ci_above_raw=0)
            for table in tables:
                r = summary[budget][table][objective]
                c['best_tap_above_raw'] += r['best_minus_raw'][0] > 0
                c['last_tap_above_raw'] += r['per_tap_minus_raw']['tap4'][0] > 0
                c['all_above_raw'] += r['all_minus_raw'][0] > 0
                c['best_tap_above_random'] += r['best_minus_random'][0] > 0
                c['last_tap_above_random'] += r['per_tap_minus_random']['tap4'][0] > 0
                c['all_above_random'] += r['all_minus_random'][0] > 0
                c['best_tap_ci_above_raw'] += r['best_minus_raw'][0] - r['best_minus_raw'][1] > 0
                c['all_ci_above_raw'] += r['all_minus_raw'][0] - r['all_minus_raw'][1] > 0
            counts.setdefault(budget, {})[objective] = {k: int(v) for k, v in c.items()}
    md += ['\n### Tables (of %d) where the anchor beats raw or the random encoder (mean over seeds)\n'
           % len(tables),
           '| labels | objective | best tap > raw | last tap > raw | all taps > raw | best tap > random '
           '| last tap > random | all > random | best tap > raw (CI) | all > raw (CI) |', '|' + '---|' * 10]
    for budget, by in counts.items():
        for objective, c in by.items():
            md.append(f'| {budget} | {objective} | ' + ' | '.join(str(v) for v in c.values()) + ' |')
    # Pretraining cost, stopping and representation rank.
    md += ['\n### Pretraining (selected recipes): best step, wall time, parameters, effective rank of each tap\n',
           '| table | objective | recipe | best step | wall s | parameters | rank tap1 | tap2 | tap3 | tap4 |',
           '|' + '---|' * 10]
    cost = {}
    for table in tables:
        us = [u for u in units if u['table'] == table]
        for objective in TRAINED + ('random',):
            key = sel[objective]['recipe']
            rs = [u['recipes'][key] for u in us]
            er = {s: float(np.mean([r['effective_rank'][s] for r in rs])) for s in rs[0]['effective_rank']}
            cost.setdefault(table, {})[objective] = dict(
                best_step=float(np.mean([r['log']['best_step'] for r in rs])),
                wall_time=float(np.mean([r['log']['wall_time'] for r in rs])),
                parameters=rs[0]['log']['parameters'], effective_rank=er)
            c = cost[table][objective]
            md.append(f'| {table} | {objective} | {key} | {c["best_step"]:.0f} | {c["wall_time"]:.0f} '
                      f'| {c["parameters"]} | ' + ' | '.join(f'{v:.1f}' for v in er.values()) + ' |')
    (Path(out) / 'stage1' / 'summary.json').write_text(json.dumps(
        dict(selection=sel, summary=summary, counts=counts, cost=cost), indent=1))
    (Path(out) / 'stage1' / 'tables.md').write_text('\n'.join(md) + '\n')
    return summary, counts


# ------------------------------------------------------------------ CLI

def run_parallel(fn, units, workers):
    if workers <= 1:
        return [fn(u) for u in units]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, units))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['stage1', 'select', 'analyze1'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--tables', nargs='*', default=list(STAGE1_TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=list(STAGE1_SEEDS))
    p.add_argument('--steps', type=int, default=MAX_STEPS)
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.command == 'stage1':
        units = [(t, s, a.out, a.steps) for s in a.seeds for t in a.tables]
        run_parallel(stage1_unit, units, a.workers)
    elif a.command == 'select':
        print(json.dumps(select_recipes(a.out), indent=1))
    elif a.command == 'analyze1':
        analyze_stage1(a.out)
        print((Path(a.out) / 'stage1' / 'tables.md').read_text())


if __name__ == '__main__':
    main()
