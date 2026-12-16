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

from ..core import continuation_step
from ..objectives import logdet_gain, residual_novelty
from ..pretraining import PretrainConfig
from ..ssl_anchors import (SSLConfig, SSLEncoder, affine_r2, decoder_jacobian_rank, effective_rank,
                           preserved_rows, pretrain_ssl)
from ..tabular import functional_model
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


def pretrain_config(seed, lr, steps=None):
    return PretrainConfig(steps=steps or MAX_STEPS, lr=lr, seed=seed)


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


# ------------------------------------------------------------------ stage 2

STAGE2_TABLES = ('synthetic', 'adult', 'california-housing')
STAGE2_ANCHORS = ('vicreg', 'vime')
STAGE2 = dict(members=4, steps=20, steering_size=512, step_size=0.2, damping=1e-2, cg_steps=30,
              tolerance_rel=2e-2, objectives=('residual', 'logdet', 'random'), wide_width=512,
              accept='drift', random_step_size=10.0)
# A random parameter direction of norm 0.2 barely moves a 600k-parameter network's outputs or
# taps (stage 2 scout: drift 0, affine R² 1.000), so the random-walk control starts each step
# at ``random_step_size`` and lets backtracking against the same drift tolerance cut it. Its
# drift is then close to the steered banks' (compare along drift, not step size).
MEMBERS = Path('runs/k3_ssl_anchors/members')
TAP4_ONLY = ('raw', 'raw+anchor', 'anchor_all', 'duplicate_2', 'duplicate_4', 'independent_2',
             'wide', 'residual_2', 'logdet_2', 'random_2')


def load_or_pretrain(pool, objective, lr, seed, table, width=256, models=None):
    """The stage 1 anchor (saved state if present, else pretrained again; training is seeded)."""
    ssl = SSLConfig(objective=objective, width=width)
    key = 'random' if objective == 'random' else recipe_key(objective, lr)
    mp = Path(models or MODELS) / f'{table}_s{seed}_{key}.pt'
    if width == 256 and mp.exists():
        model = SSLEncoder(pool.shape[1], ssl)
        model.load_state_dict(torch.load(mp))
        return model.eval(), None
    model, log = pretrain_ssl(pool, ssl, pretrain_config(seed, lr or 1e-3))
    return model, log['wall_time']


def walk_member(run, t0, rows_out, teacher, objective, generator, cfg, tolerance, step_size=None):
    t, steps = t0.clone(), []
    output = lambda v: run(v, rows_out)[0]  # noqa: E731
    for s in range(cfg['steps']):
        t, info = continuation_step(t, output, teacher, None if s == 0 else objective,
                                    damping=cfg['damping'], step_size=step_size or cfg['step_size'],
                                    cg_steps=cfg['cg_steps'], tolerance=tolerance,
                                    generator=generator, accept=cfg['accept'])
        steps.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size', 'cg_relative_residual',
                                               'cg_iterations', 'objective_decreased')})
    return t, steps


def stage2_unit(args):
    table, seed, anchor_objective, out = args
    path = Path(out) / 'stage2' / 'raw' / f'{table}_{anchor_objective}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    cfg = STAGE2
    sel = json.loads((Path(out) / 'stage1' / 'selection.json').read_text())
    lr = sel[anchor_objective]['lr']
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:cfg['steering_size']], x[parts[2]]
    prober = Prober(task, seed)
    anchor, _ = load_or_pretrain(pool, anchor_objective, lr, seed, table)
    ssl, width = anchor.cfg, anchor.cfg.width
    gen = torch.Generator().manual_seed(seed + 42)
    sx, hx = preserved_rows(steer, pool, ssl, gen), preserved_rows(hold, pool, ssl, gen)
    gen_state = gen.get_state()
    t0, run = functional_model(anchor)
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
        out_var = float(hold_teacher.var(0).mean())
        z_pool0, z_hold0 = run(t0, pool)[1].numpy(), run(t0, hold)[1].numpy()
    tolerance = cfg['tolerance_rel'] * out_var
    last = slice((ssl.blocks - 1) * width, ssl.blocks * width)
    fit_rows = np.arange(len(pool))
    both0 = np.concatenate([z_pool0, z_hold0])
    eval_rows = np.arange(len(pool), len(both0))

    def taps_of(theta):
        return [t for t in tap_split(prober.features(run, theta), width)]

    anchor_taps = taps_of(t0)
    # HNC and random-walk banks.
    banks_feats, member_logs = {}, {}
    for name in cfg['objectives']:
        g = torch.Generator()
        g.set_state(gen_state.clone())
        members, logs = [t0], []
        for i in range(cfg['members']):
            with torch.no_grad():
                existing = torch.cat([run(t, steer)[1][:, last] for t in members], dim=1)

            def objective(t, existing=existing):
                z = run(t, steer)[1][:, last]
                return logdet_gain(z, existing) if name == 'logdet' else residual_novelty(z, existing)
            tag = '' if cfg['damping'] == 1e-2 and cfg['cg_steps'] == 30 else \
                f"_d{cfg['damping']:g}_cg{cfg['cg_steps']}"
            cache = Path(MEMBERS) / f'{table}_{anchor_objective}_s{seed}_{name}_m{i + 1}{tag}.pt'
            if cache.exists():
                saved = torch.load(cache)
                t, steps, wall = saved['theta'], saved['steps'], saved['wall_time']
                g.set_state(saved['generator'])
            else:
                start = time.perf_counter()
                t, steps = walk_member(run, t0, sx, teacher, None if name == 'random' else objective,
                                       g, cfg, tolerance,
                                       cfg['random_step_size'] if name == 'random' else None)
                wall = time.perf_counter() - start
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(theta=t, steps=steps, wall_time=wall, generator=g.get_state()), cache)
            with torch.no_grad():
                pred = run(t, hx)[0]
                zp, zh = run(t, pool)[1].numpy(), run(t, hold)[1].numpy()
                prev_h = torch.cat([run(p, hold)[1][:, last] for p in members], dim=1)
                zt = torch.as_tensor(zh[:, last])
                both = np.concatenate([zp, zh])
                per_tap = {}
                for k in range(ssl.blocks):
                    sl = slice(k * width, (k + 1) * width)
                    per_tap[f'tap{k + 1}'] = dict(
                        affine_r2=affine_r2(both[:, sl], both0[:, sl], fit_rows, eval_rows),
                        relative_change=float(np.linalg.norm(zh[:, sl] - z_hold0[:, sl])
                                              / np.linalg.norm(z_hold0[:, sl])),
                        effective_rank=effective_rank(zh[:, sl]))
            logs.append(dict(
                member=i + 1, wall_time=wall,
                accepted_steps=int(sum(bool(s['accepted']) for s in steps)),
                objective_decreased_steps=int(sum(bool(s['objective_decreased']) for s in steps)),
                mean_cg_relative_residual=float(np.mean([s['cg_relative_residual'] for s in steps])),
                max_cg_relative_residual=float(np.max([s['cg_relative_residual'] for s in steps])),
                mean_cg_iterations=float(np.mean([s['cg_iterations'] for s in steps])),
                mean_step_size=float(np.mean([s['step_size'] for s in steps])),
                heldout_teacher_mse=float((pred - hold_teacher).square().mean()),
                heldout_teacher_mse_rel=float((pred - hold_teacher).square().mean()) / out_var,
                novelty_out_of_sample=float(residual_novelty(zt, prev_h)),
                novelty_vs_anchor_out_of_sample=float(residual_novelty(
                    zt, torch.as_tensor(z_hold0[:, last]))),
                relative_weight_distance=float((t - t0).norm() / t0.norm()),
                taps=per_tap, jacobian=decoder_jacobian_rank(anchor, t, run, hold)))
            members.append(t)
            print(f'stage2 {table} {anchor_objective} s{seed} {name} m{i + 1} '
                  f'drift/var={logs[-1]["heldout_teacher_mse_rel"]:.4f} '
                  f'R2tap4={per_tap[f"tap{ssl.blocks}"]["affine_r2"]:.3f} {wall:.0f}s', flush=True)
        banks_feats[name] = [taps_of(t) for t in members[1:]]
        member_logs[name] = logs
    # Controls: independent anchors, a single wider anchor, the random encoder.
    times = {'independent': [], 'wide': None}
    ind = []
    for i in range(cfg['members']):
        start = time.perf_counter()
        m, _ = pretrain_ssl(pool, ssl, pretrain_config(seed + 100 + i, lr))
        times['independent'].append(time.perf_counter() - start)
        ind.append(tap_features(m, prober.x))
    start = time.perf_counter()
    wide, _ = pretrain_ssl(pool, SSLConfig(objective=anchor_objective, width=cfg['wide_width']),
                           pretrain_config(seed, lr))
    times['wide'] = time.perf_counter() - start
    wide_taps = tap_features(wide, prober.x)
    rnd = tap_features(pretrain_ssl(pool, SSLConfig(objective='random'), pretrain_config(seed, 1e-3))[0],
                       prober.x)
    raw = prober.x.numpy()
    scores = {}
    for k in range(ssl.blocks):
        a = anchor_taps[k]
        banks = {'anchor': [a], 'random_encoder': [rnd[k]], 'independent_4': [a] + [f[k] for f in ind],
                 'duplicate_4': [a] * 5}
        for name in cfg['objectives']:
            banks[f'{name}_4'] = [a] + [f[k] for f in banks_feats[name]]
        if k == ssl.blocks - 1:
            banks.update({'raw': [raw], 'raw+anchor': [raw, a],
                          'anchor_all': [np.concatenate(anchor_taps, axis=1)],
                          'duplicate_2': [a] * 3, 'independent_2': [a] + [f[k] for f in ind[:2]],
                          'wide': [wide_taps[k]]})
            for name in cfg['objectives']:
                banks[f'{name}_2'] = [a] + [f[k] for f in banks_feats[name][:2]]
        scores[f'tap{k + 1}'] = {b: prober.score(v) for b, v in banks.items()}
    result = dict(table=table, seed=seed, anchor=anchor_objective, recipe=recipe_key(anchor_objective, lr),
                  task=task['task'], stage2=dict(cfg), tolerance=tolerance, output_variance=out_var,
                  parameters=int(t0.numel()), probe_pool=int(len(prober.y)),
                  anchor_jacobian=decoder_jacobian_rank(anchor, t0, run, hold),
                  anchor_effective_rank={f'tap{k + 1}': effective_rank(z_hold0[:, k * width:(k + 1) * width])
                                         for k in range(ssl.blocks)},
                  scores=scores, members=member_logs, times=times)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'stage2 {table} {anchor_objective} s{seed} done', flush=True)
    return str(path)


def tap_split(z, width):
    """Split a concatenated tap matrix into per-tap blocks of ``width`` columns."""
    return [z[:, k:k + width] for k in range(0, z.shape[1], width)]


STAGE2_COMPARE = ('anchor', 'independent_4', 'duplicate_4', 'random_4', 'random_encoder')
STAGE2_COMPARE_TAP4 = ('raw', 'raw+anchor', 'anchor_all', 'wide')


def analyze_stage2(out=OUT):
    """Paired per-seed gains of each bank, per tap, against the control set; member diagnostics."""
    units = _load(out, 'stage2')
    groups = {}
    for u in units:
        groups.setdefault((u['table'], u['anchor']), []).append(u)
    md, summary = [], {}
    for budget in ('full', 'l64'):
        md += [f'\n### {budget} labels: bank minus control, points, mean ± 95 % t-interval over seeds '
               '(n seeds in brackets)\n',
               '| table | anchor | tap | bank | score | − anchor | − independent (same size) | − duplicate '
               '| − random walk (same size) | − random encoder | − wide | − raw | − raw+anchor | − anchor all taps |',
               '|' + '---|' * 14]
        for (table, anchor), us in sorted(groups.items()):
            us = sorted(us, key=lambda u: u['seed'])
            for tap_name in us[0]['scores']:
                sc = lambda b: np.array([u['scores'][tap_name][b][budget] for u in us])  # noqa: E731
                have = us[0]['scores'][tap_name]
                for bank in ('residual_4', 'logdet_4', 'random_4', 'residual_2', 'logdet_2'):
                    if bank not in have:
                        continue
                    m = bank.split('_')[1]
                    ref = {'anchor': 'anchor', 'independent': f'independent_{m}',
                           'duplicate': f'duplicate_{m}', 'random walk': f'random_{m}',
                           'random encoder': 'random_encoder', 'wide': 'wide', 'raw': 'raw',
                           'raw+anchor': 'raw+anchor', 'anchor all taps': 'anchor_all'}
                    diffs = {}
                    for label, ctrl in ref.items():
                        if ctrl in have and ctrl != bank:
                            diffs[label] = ci95(sc(bank) - sc(ctrl))
                    summary.setdefault(budget, {}).setdefault(f'{table}/{anchor}', {}).setdefault(
                        tap_name, {})[bank] = dict(score=float(sc(bank).mean()), diffs=diffs)
                    cells = ' | '.join(fmt(diffs[l]) if l in diffs else '—' for l in ref)
                    md.append(f'| {table} | {anchor} | {tap_name} | {bank} | {sc(bank).mean():.3f} '
                              f'[{len(us)}] | {cells} |')
    # Pooled over (table, anchor) groups: mean of group means, t-interval across groups,
    # and counts of groups whose own interval lies entirely above or below zero.
    md += ['\n### Pooled over the (table, anchor) groups, 4-member banks: mean of group means ± 95 % '
           't-interval across groups; groups with interval above / below zero\n',
           '| labels | tap | bank | − anchor | − independent | − random walk | − random encoder | − anchor all taps |',
           '|' + '---|' * 8]
    pooled = {}
    for budget in ('full', 'l64'):
        for tap_name in ('tap1', 'tap2', 'tap3', 'tap4'):
            for bank in ('residual_4', 'logdet_4', 'random_4'):
                cells = []
                for label in ('anchor', 'independent', 'random walk', 'random encoder', 'anchor all taps'):
                    vals = [g[tap_name][bank]['diffs'][label] for g in summary[budget].values()
                            if label in g.get(tap_name, {}).get(bank, {}).get('diffs', {})]
                    if not vals:
                        cells.append('—')
                        continue
                    means = [v[0] for v in vals]
                    m, h = ci95(means)
                    up = sum(v[0] - v[1] > 0 for v in vals)
                    down = sum(v[0] + v[1] < 0 for v in vals)
                    pooled.setdefault(budget, {}).setdefault(tap_name, {}).setdefault(bank, {})[label] = dict(
                        mean=m, half_width=h, groups=len(vals), above=up, below=down)
                    cells.append(f'{fmt((m, h))} ({up}↑ {down}↓ of {len(vals)})')
                md.append(f'| {budget} | {tap_name} | {bank} | ' + ' | '.join(cells) + ' |')
    # Member diagnostics (means over seeds and members).
    md += ['\n### Walk diagnostics (mean over seeds and the 4 members of each bank)\n',
           '| table | anchor | walk | held-out drift / output var | accepted | objective fell | CG residual (max) '
           '| CG iters | novelty vs anchor (tap4, held-out) | affine R² tap1 | tap2 | tap3 | tap4 '
           '| rel. change tap4 | Jacobian rank (anchor → member) | member s | independent s |',
           '|' + '---|' * 17]
    diag = {}
    for (table, anchor), us in sorted(groups.items()):
        for name in us[0]['members']:
            ms = [m for u in us for m in u['members'][name]]
            g = lambda f: float(np.mean([f(m) for m in ms]))  # noqa: E731
            ntap = len(ms[0]['taps'])
            r2 = [g(lambda m, k=k: m['taps'][f'tap{k + 1}']['affine_r2']) for k in range(ntap)]
            d = dict(drift_rel=g(lambda m: m['heldout_teacher_mse_rel']),
                     accepted=g(lambda m: m['accepted_steps']),
                     objective_decreased=g(lambda m: m['objective_decreased_steps']),
                     cg_residual=g(lambda m: m['mean_cg_relative_residual']),
                     cg_residual_max=float(np.max([m['max_cg_relative_residual'] for m in ms])),
                     cg_iterations=g(lambda m: m['mean_cg_iterations']),
                     novelty_vs_anchor=g(lambda m: m['novelty_vs_anchor_out_of_sample']),
                     affine_r2=r2, change_last=g(lambda m: m['taps'][f'tap{ntap}']['relative_change']),
                     jacobian_anchor=float(np.mean([u['anchor_jacobian']['jacobian_rank'] for u in us])),
                     jacobian_member=g(lambda m: m['jacobian']['jacobian_rank']),
                     member_time=g(lambda m: m['wall_time']),
                     independent_time=float(np.mean([t for u in us for t in u['times']['independent']])))
            diag.setdefault(f'{table}/{anchor}', {})[name] = d
            md.append(f'| {table} | {anchor} | {name} | {d["drift_rel"]:.4f} | {d["accepted"]:.1f}/20 '
                      f'| {d["objective_decreased"]:.1f} | {d["cg_residual"]:.3f} ({d["cg_residual_max"]:.3f}) '
                      f'| {d["cg_iterations"]:.0f} | {d["novelty_vs_anchor"]:.3f} | '
                      + ' | '.join(f'{v:.3f}' for v in r2)
                      + f' | {d["change_last"]:.3f} | {d["jacobian_anchor"]:.0f} → {d["jacobian_member"]:.1f} '
                      f'| {d["member_time"]:.0f} | {d["independent_time"]:.0f} |')
    (Path(out) / 'stage2' / 'summary.json').write_text(json.dumps(dict(summary=summary, pooled=pooled, diagnostics=diag),
                                                                 indent=1))
    (Path(out) / 'stage2' / 'tables.md').write_text('\n'.join(md) + '\n')
    return summary, diag


# ------------------------------------------------------------------ CLI

def run_parallel(fn, units, workers):
    if workers <= 1:
        return [fn(u) for u in units]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, units))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['stage1', 'select', 'analyze1', 'stage2', 'analyze2'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--tables', nargs='*', default=list(STAGE1_TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=list(STAGE1_SEEDS))
    p.add_argument('--steps', type=int, default=MAX_STEPS)
    p.add_argument('--anchors', nargs='*', default=list(STAGE2_ANCHORS))
    p.add_argument('--damping', type=float, default=STAGE2['damping'])
    p.add_argument('--cg-steps', type=int, default=STAGE2['cg_steps'])
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.command == 'stage1':
        units = [(t, s, a.out, a.steps) for s in a.seeds for t in a.tables]
        run_parallel(stage1_unit, units, a.workers)
    elif a.command == 'select':
        print(json.dumps(select_recipes(a.out), indent=1))
    elif a.command == 'stage2':
        STAGE2.update(damping=a.damping, cg_steps=a.cg_steps)
        tables = a.tables if a.tables != list(STAGE1_TABLES) else list(STAGE2_TABLES)
        units = [(t, s, o, a.out) for s in a.seeds for o in a.anchors for t in tables]
        run_parallel(stage2_unit, units, a.workers)
    elif a.command == 'analyze2':
        analyze_stage2(a.out)
        print((Path(a.out) / 'stage2' / 'tables.md').read_text())
    elif a.command == 'analyze1':
        analyze_stage1(a.out)
        print((Path(a.out) / 'stage1' / 'tables.md').read_text())


if __name__ == '__main__':
    main()
