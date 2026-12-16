"""K2: controlled latent-factor positive test of HNC (see plans/round3b-briefs.md).

Stages (each writes under ``--runs``, default ``runs/k2``; weights never go in
``results/``):

    python -m hnc_repr.experiments.latent_factors anchors --workers 4
    python -m hnc_repr.experiments.latent_factors walks --workers 4
    python -m hnc_repr.experiments.latent_factors probe --workers 4
    python -m hnc_repr.experiments.latent_factors analyze

``anchors`` trains, per seed (one generated world per seed): the supervised
source anchor A, ``INDEPENDENT`` independent A anchors, a wider A anchor
(representation 64 x 4), the VIME anchor B and one independent B anchor.
``walks`` runs the HNC walks of ``WALKS`` from A and B. ``probe`` computes walk
diagnostics on held-out rows and probe scores on the probe pool. ``analyze``
writes ``results/k2_latent_factors/summary.json`` and ``tables.md``.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..evaluation import tuned_probe
from ..latent_factors import (TASKS, TapNet, compare, flat, head_spectrum, make_objective,
                              make_world, preserved_inputs, targets, train_anchor, walk,
                              world_splits)
from .h2_pareto import probe_splits as stratified_splits
from .strong_anchor import ci95, regression_splits, tuned_ridge

RUNS = Path('runs/k2')
OUT = Path('results/k2_latent_factors')
SEEDS = (0, 1, 2, 3, 4)
ARCH = dict(width=256, depth=4, rep=64)
ANCHOR_STEPS = 3000
INDEPENDENT = 7            # extra independent A anchors (3 for matched count, 7 for matched time cap)
STEERING = {'supervised': 1024, 'vime': 512}   # vime preserves clean + corrupted rows (1024 inputs)
SOLVER = dict(relative_damping=1e-3, precondition='jacobi', cg_steps=50, step_size=2.0,
              tolerance=5e-2, restore_steps=6)
STEPS = 100
CHECKPOINTS = (10, 25, 50, 100)
# name -> (objective spec, acceptance rule, members). Pruned for the ~3 hour budget:
# no walk steered to the s2*s3 interaction (it is still probed) and a 2-member logdet bank.
WALKS = {
    'supervised': {
        'random': ('random', 'drift', 3),
        'readout_s2': ('readout:s2', 'drift', 1),
        'readout_s2_obj': ('readout:s2', 'objective', 1),
        'readout_s3': ('readout:s3', 'drift', 1),
        'readout_s4': ('readout:s4', 'drift', 1),
        'select_s2_s3': ('select:s2:s3', 'drift', 1),
        'residual': ('residual', 'drift', 3),
        'residual_obj': ('residual', 'objective', 1),
        'logdet': ('logdet', 'drift', 2),
    },
    'vime': {
        'random': ('random', 'drift', 1),
        'readout_s2': ('readout:s2', 'drift', 1),
        'residual': ('residual', 'drift', 3),
    },
}
BUDGETS = (16, 64, 256, None)
REPEATS = 10


def budget_name(b):
    return 'full' if b is None else f'l{b}'


class Seed:
    """World, splits and tensors for one seed."""

    def __init__(self, seed, kind='supervised'):
        self.seed, self.kind = seed, kind
        self.world = make_world(seed)
        self.x = self.world['x']
        self.splits = world_splits(len(self.x), seed, steering=STEERING[kind])
        self.pre = self.x[self.splits['pretrain']]
        self.steer = self.x[self.splits['steer']]
        self.hold = self.x[self.splits['heldout']]
        self.pool = self.x[self.splits['pool']]
        self.source = self.world['source']

    def dir(self, runs):
        return Path(runs) / f'seed{self.seed}'

    def model(self, kind, rep=None):
        rep = rep or ARCH['rep']
        return TapNet(self.x.shape[1], ARCH['width'], ARCH['depth'], rep, kind)

    def load(self, runs, name, kind=None, rep=None):
        kind = kind or self.kind
        m = self.model(kind, rep)
        m.load_state_dict(torch.load(self.dir(runs) / f'{name}.pt'))
        return m.eval()


def anchor_unit(args):
    seed, name, kind, rep, model_seed, runs = args
    torch.set_num_threads(1)
    s = Seed(seed, kind)
    path = s.dir(runs) / f'{name}.pt'
    if path.exists():
        return json.loads((s.dir(runs) / f'{name}.json').read_text())
    y = s.source[s.splits['pretrain']] if kind == 'supervised' else None
    m, info = train_anchor(s.pre, y, kind=kind, width=ARCH['width'], depth=ARCH['depth'],
                           rep=rep, steps=ANCHOR_STEPS, seed=model_seed)
    with torch.no_grad():
        out, _ = m(s.hold)
        if kind == 'supervised':
            info['heldout_source_accuracy'] = float(
                (out.argmax(1).numpy() == s.source[s.splits['heldout']]).mean())
    info.update(seed=seed, name=name, kind=kind, rep=rep, model_seed=model_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), path)
    (s.dir(runs) / f'{name}.json').write_text(json.dumps(info))
    return info


def anchor_jobs(runs, seeds):
    jobs = []
    for seed in seeds:
        base = 1000 * seed
        jobs.append((seed, 'A', 'supervised', ARCH['rep'], base))
        jobs += [(seed, f'A_ind{j}', 'supervised', ARCH['rep'], base + 1 + j)
                 for j in range(INDEPENDENT)]
        jobs.append((seed, 'A_wide', 'supervised', ARCH['rep'] * 4, base + 50))
        jobs.append((seed, 'B', 'vime', ARCH['rep'], base + 100))
        jobs.append((seed, 'B_ind0', 'vime', ARCH['rep'], base + 101))
    return [j + (runs,) for j in jobs]


def walk_unit(args):
    seed, kind, name, runs = args
    torch.set_num_threads(1)
    spec, accept, members = WALKS[kind][name]
    s = Seed(seed, kind)
    prefix = 'A' if kind == 'supervised' else 'B'
    d = s.dir(runs) / 'walks'
    d.mkdir(parents=True, exist_ok=True)
    done = d / f'{prefix}_{name}.json'
    if done.exists():
        return json.loads(done.read_text())['summary']
    model = s.load(runs, prefix, kind)
    theta0, run = flat(model)
    inputs = preserved_inputs(model, s.steer, s.pre, seed)
    output = lambda t: run(t, inputs)[0]
    target = output(theta0).detach()
    steer_targets = {k: targets(s.world['tasks'][k][s.splits['steer']], v)
                     for k, v in TASKS.items()}
    previous = [run(theta0, s.steer)[1].detach()]
    logs = []
    for m in range(members):
        gen = torch.Generator().manual_seed(7_000 + 100 * seed + 10 * m + sum(map(ord, name)) % 97)
        objective = make_objective(run, s.steer, spec, steer_targets=steer_targets,
                                   existing=torch.cat(previous, dim=1))
        start = time.perf_counter()
        theta, saved, log = walk(theta0, output, target, objective, steps=STEPS,
                                 checkpoints=CHECKPOINTS, generator=gen, accept=accept,
                                 state={'generator': torch.Generator().manual_seed(seed + m)},
                                 **SOLVER)
        wall = time.perf_counter() - start
        for step, th in saved.items():
            torch.save(th, d / f'{prefix}_{name}_m{m}_s{step}.pt')
        previous.append(run(theta, s.steer)[1].detach())
        logs.append({'member': m, 'wall_seconds': wall, 'log': log})
    summary = {'seed': seed, 'kind': kind, 'name': name, 'spec': spec, 'accept': accept,
               'members': members, 'wall_seconds': [l['wall_seconds'] for l in logs],
               'accepted_fraction': [float(np.mean([r['accepted'] for r in l['log']])) for l in logs],
               'mean_cg_residual': [float(np.mean([r['cg_relative_residual'] for r in l['log']]))
                                    for l in logs],
               'mean_step_size': [float(np.mean([r['step_size'] for r in l['log']])) for l in logs],
               'objective_decreased_fraction': [float(np.mean([bool(r['objective_decreased'])
                                                for r in l['log']])) for l in logs]}
    done.write_text(json.dumps({'summary': summary, 'logs': logs}))
    return summary


def walk_jobs(runs, seeds):
    jobs = []
    for seed in seeds:
        for kind, walks in WALKS.items():
            jobs += [(seed, kind, name, runs) for name in walks]
    # Longest first: banks of three members, then single walks.
    return sorted(jobs, key=lambda j: -WALKS[j[1]][j[2]][2])


class Prober:
    """Paired probe splits on the probe pool, one set per task, nested across budgets."""

    def __init__(self, s):
        self.s = s
        self.y = {k: s.world['tasks'][k][s.splits['pool']] for k in TASKS}
        self.splits = {}
        for k, kind in TASKS.items():
            if kind == 'clf':
                # Same train/test halves for every budget; budgets are nested prefixes.
                self.splits[k] = {b: stratified_splits(self.y[k], s.seed, REPEATS, b or 0)
                                  for b in BUDGETS}
            else:
                self.splits[k] = {b: regression_splits(len(self.y[k]), s.seed, REPEATS, b or 0)
                                  for b in BUDGETS}

    def score(self, blocks, tasks=tuple(TASKS)):
        tasks = tuple(TASKS) if tasks is None else tasks
        out = {}
        for k in tasks:
            y = self.y[k]
            for b in BUDGETS:
                vals = []
                for split in self.splits[k][b]:
                    tr = split[0] if b is None else split[2]
                    te = split[1]
                    a, c = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
                    if TASKS[k] == 'clf':
                        vals.append(tuned_probe(a, c, y[tr], y[te], seed=self.s.seed)['accuracy'])
                    else:
                        vals.append(tuned_ridge(a, c, y[tr], y[te], clip=True)['r2'])
                out[f'{k}/{budget_name(b)}'] = float(np.mean(vals))
        return out


PROBE_PARTS = 4


def probe_unit(args):
    """Probe one share of the feature sets of (seed, kind); part 0 also writes diagnostics."""
    seed, kind, runs, part = args
    torch.set_num_threads(1)
    import warnings
    warnings.filterwarnings('ignore')
    s = Seed(seed, kind)
    prefix = 'A' if kind == 'supervised' else 'B'
    path = s.dir(runs) / f'probe_{prefix}_p{part}.json'
    if path.exists() or (s.dir(runs) / f'probe_{prefix}.json').exists():
        return {'seed': seed, 'kind': kind, 'part': part, 'cached': True}
    anchor = s.load(runs, prefix, kind)
    theta0, run = flat(anchor)
    feats = lambda th: run(th, s.pool)[1].detach().numpy()
    with torch.no_grad():
        anchor_f = anchor(s.pool)[1].numpy()
        anchor_taps = [t.numpy() for t in anchor(s.pool, return_taps=True)[2]]
    prober = Prober(s)
    sets, diag = {}, {}
    # Optional per-set task lists (default: every task). The logistic probes are the
    # expensive part, so drift-front sets and multi-block sets skip the s1_bin sanity task.
    tasks = {}
    ridge_tasks = tuple(k for k, v in TASKS.items() if v == 'reg')
    no_sanity = tuple(k for k in TASKS if k != 's1_bin')
    sets['anchor'] = [anchor_f]
    sets['dup4'] = [anchor_f] * 4
    sets['raw'] = [s.pool.numpy()]
    sets['raw+anchor'] = [s.pool.numpy(), anchor_f]
    for i, tap in enumerate(anchor_taps[:-1]):
        sets[f'anchor_tap{i}'] = [tap]
    sets['anchor_taps_concat'] = anchor_taps
    torch.manual_seed(90_000 + seed)
    init = s.model(kind).eval()
    with torch.no_grad():
        sets['random_init'] = [init(s.pool)[1].numpy()]
    inds = sorted(p.stem for p in s.dir(runs).glob(f'{prefix}_ind*.pt'))
    ind_f = []
    for name in inds:
        m = s.load(runs, name, kind)
        with torch.no_grad():
            ind_f.append(m(s.pool)[1].numpy())
        if part == 0:
            diag[f'independent/{name}'] = compare(flat(m)[1], flat(m)[0], theta0, s.hold,
                                                  ref_run=run)
    for k in sorted({1, 3, len(ind_f)}):
        if k <= len(ind_f):
            sets[f'independent{k}'] = [anchor_f] + ind_f[:k]
    if kind == 'supervised':
        wide = s.load(runs, 'A_wide', kind, rep=ARCH['rep'] * 4)
        with torch.no_grad():
            sets['wider'] = [wide(s.pool)[1].numpy()]
    # Pairwise independent-anchor calibration (anchor vs each, and among independents).
    for name, (spec, accept, members) in WALKS[kind].items():
        member_f = []
        for m in range(members):
            for step in CHECKPOINTS:
                th = torch.load(s.dir(runs) / 'walks' / f'{prefix}_{name}_m{m}_s{step}.pt')
                key = f'{name}/m{m}/s{step}'
                rep = compare(run, th, theta0, s.hold) if part == 0 else {}
                if part == 0:
                    rep['head_singular_values'] = head_spectrum(run, th).tolist()
                if kind == 'supervised' and part == 0:
                    with torch.no_grad():
                        out = run(th, s.hold)[0].argmax(1).numpy()
                        ref = run(theta0, s.hold)[0].argmax(1).numpy()
                    rep['source_agreement'] = float((out == ref).mean())
                    rep['source_accuracy'] = float(
                        (out == s.source[s.splits['heldout']]).mean())
                if part == 0:
                    diag[key] = rep
                if step == STEPS:
                    member_f.append(feats(th))
                elif members == 1:
                    # Drift-indexed front for single walks: member alone at each checkpoint.
                    sets[f'{name}@{step}'] = [feats(th)]
                    tasks[f'{name}@{step}'] = ridge_tasks + (('s4',) if 's4' in spec else ())
        if members == 1:
            sets[f'{name}@{STEPS}'] = [member_f[0]]
            sets[f'anchor+{name}'] = [anchor_f, member_f[0]]
        else:
            sets[f'{name}@{STEPS}'] = [member_f[0]]
            for k in sorted({1, members}):
                sets[f'anchor+{name}{k}'] = [anchor_f] + member_f[:k]
    diag['anchor/head_singular_values'] = head_spectrum(run, theta0).tolist()
    for name, blocks in sets.items():
        if name in tasks:
            continue
        if name == 'dup4':
            # The logistic probe is exactly duplication-invariant (total scaling); only ridge
            # (block scaling) can differ, so score ridge tasks only.
            tasks[name] = ridge_tasks
        elif name.startswith('anchor_tap') or name == f'independent{INDEPENDENT}':
            # Wide sets (256 to 1,088 columns) make the tuned logistic probe very slow;
            # score them on the ridge tasks only (pruned for the time budget).
            tasks[name] = ridge_tasks
        elif not (name in ('anchor', 'raw', 'wider') or name.endswith(f'@{STEPS}')):
            # The s1_bin sanity task is scored on the anchor, raw, wider anchor and members only.
            tasks[name] = no_sanity
    # Scores are saved after every set so an interrupted run resumes where it stopped.
    partial = s.dir(runs) / f'probe_{prefix}_p{part}.partial.json'
    scores = json.loads(partial.read_text())['scores'] if partial.exists() else {}
    for i, (name, blocks) in enumerate(sets.items()):
        if i % PROBE_PARTS == part and name not in scores:
            scores[name] = prober.score(blocks, tasks.get(name))
            partial.write_text(json.dumps({'scores': scores}))
    result = {'seed': seed, 'kind': kind, 'scores': scores, 'diagnostics': diag}
    path.write_text(json.dumps(result))
    partial.unlink(missing_ok=True)
    return {'seed': seed, 'kind': kind, 'part': part, 'sets': len(scores)}


def merge_probe_parts(runs, seed, kind):
    """Merge ``probe_<X>_p*.json`` into ``probe_<X>.json`` once every part exists."""
    prefix = 'A' if kind == 'supervised' else 'B'
    d = Path(runs) / f'seed{seed}'
    parts = [d / f'probe_{prefix}_p{p}.json' for p in range(PROBE_PARTS)]
    if not all(p.exists() for p in parts):
        return False
    merged = {'seed': seed, 'kind': kind, 'scores': {}, 'diagnostics': {}}
    for p in parts:
        r = json.loads(p.read_text())
        merged['scores'].update(r['scores'])
        merged['diagnostics'].update(r['diagnostics'])
    (d / f'probe_{prefix}.json').write_text(json.dumps(merged))
    for p in parts:
        p.unlink()
    return True


def _load_results(runs, seeds):
    res = {}
    for kind, prefix in (('supervised', 'A'), ('vime', 'B')):
        for seed in seeds:
            path = Path(runs) / f'seed{seed}' / f'probe_{prefix}.json'
            if path.exists():
                res.setdefault(kind, {})[seed] = json.loads(path.read_text())
    walks = {}
    for path in Path(runs).glob('seed*/walks/*.json'):
        w = json.loads(path.read_text())['summary']
        walks.setdefault(w['kind'], {}).setdefault(w['name'], {})[w['seed']] = w
    anchors = {}
    for path in Path(runs).glob('seed*/*.json'):
        if path.name.startswith('probe_'):
            continue
        info = json.loads(path.read_text())
        anchors.setdefault(info['name'], {})[info['seed']] = info
    return res, walks, anchors


def paired(res, a, b, metric):
    """Per-seed ``a - b`` for one score key, its mean and 95 % t half-width."""
    vals = [r['scores'][a][metric] - r['scores'][b][metric] for r in res.values()
            if a in r['scores'] and b in r['scores'] and metric in r['scores'][a]
            and metric in r['scores'][b]]
    m, h = ci95(vals) if vals else (float('nan'), float('nan'))
    return {'mean': m, 'half_width': h, 'n': len(vals), 'per_seed': vals}


def mean_over(res, getter):
    vals = []
    for r in res.values():
        try:
            vals.append(getter(r))
        except KeyError:
            pass
    m, h = ci95(vals) if vals else (float('nan'), float('nan'))
    return {'mean': m, 'half_width': h, 'n': len(vals)}


def _fmt(d, scale=100, digits=1):
    if d['n'] == 0 or not np.isfinite(d['mean']):
        return 'n/a'
    h = '' if not np.isfinite(d['half_width']) else f' ± {d["half_width"] * scale:.{digits}f}'
    return f'{d["mean"] * scale:+.{digits}f}{h}'


def _fmt_level(d, digits=3):
    if d['n'] == 0:
        return 'n/a'
    h = '' if not np.isfinite(d['half_width']) else f' ± {d["half_width"]:.{digits}f}'
    return f'{d["mean"]:.{digits}f}{h}'


def _member_keys(diag, name):
    return [k for k in diag if k.startswith(f'{name}/m') and k.endswith(f'/s{STEPS}')]


def analyze(runs=RUNS, out=OUT, seeds=SEEDS):
    """Write ``summary.json`` and ``tables.md`` from the probe results."""
    res, walks, anchors = _load_results(runs, seeds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metric_names = [f'{k}/{budget_name(b)}' for k in TASKS for b in BUDGETS]
    summary = {'config': {'arch': ARCH, 'anchor_steps': ANCHOR_STEPS, 'steering': STEERING,
                          'solver': SOLVER, 'steps': STEPS, 'checkpoints': CHECKPOINTS,
                          'walks': WALKS, 'budgets': [budget_name(b) for b in BUDGETS],
                          'repeats': REPEATS, 'seeds': list(seeds)}}
    lines = ['# K2 tables (generated by `latent_factors analyze`)', '',
             'Scores are probe accuracy (s1_bin, s4) or clipped tuned-ridge R² (s1, s2, s3, s2s3) '
             'on the probe pool, mean of 10 resplits per seed. Differences are paired per seed, '
             'mean ± 95 % t half-width over seeds, in points (x100).', '']
    # Anchors.
    summary['anchors'] = {name: {'train_seconds': float(np.mean([v['train_seconds'] for v in d.values()])),
                                 'heldout_source_accuracy': float(np.mean(
                                     [v.get('heldout_source_accuracy', np.nan) for v in d.values()]))}
                          for name, d in anchors.items()}
    for kind, prefix in (('supervised', 'A'), ('vime', 'B')):
        r = res.get(kind, {})
        if not r:
            continue
        sets = sorted({k for v in r.values() for k in v['scores']})
        levels = {s_: {m: mean_over(r, lambda x, s_=s_, m=m: x['scores'][s_][m]) for m in metric_names}
                  for s_ in sets}
        summary[f'levels_{prefix}'] = levels
        lines += [f'## Anchor {prefix} ({kind}): probe levels (mean over seeds)', '',
                  '| set | ' + ' | '.join(metric_names) + ' |',
                  '|---|' + '---|' * len(metric_names)]
        for s_ in sets:
            lines.append(f'| {s_} | ' + ' | '.join(
                f'{levels[s_][m]["mean"]:.3f}' if levels[s_][m]['n'] else '' for m in metric_names) + ' |')
        lines.append('')
        # Paired differences against the anchor and key controls.
        comps = {}
        for s_ in sets:
            if s_ == 'anchor':
                continue
            comps[f'{s_} - anchor'] = {m: paired(r, s_, 'anchor', m) for m in metric_names}
        for bank in [s_ for s_ in sets if s_.startswith('anchor+')]:
            for ctrl in ('anchor+random1', 'anchor+random3', 'independent1', 'independent3',
                         f'independent{INDEPENDENT}', 'wider', 'raw+anchor', 'dup4'):
                if ctrl in sets and ctrl != bank:
                    comps[f'{bank} - {ctrl}'] = {m: paired(r, bank, ctrl, m) for m in metric_names}
        for s_ in [s_ for s_ in sets if s_.endswith(f'@{STEPS}') and not s_.startswith('random')]:
            if f'random@{STEPS}' in sets:
                comps[f'{s_} - random@{STEPS}'] = {m: paired(r, s_, f'random@{STEPS}', m)
                                                   for m in metric_names}
        summary[f'paired_{prefix}'] = comps
        lines += [f'## Anchor {prefix}: paired differences (points)', '',
                  '| comparison | ' + ' | '.join(metric_names) + ' |',
                  '|---|' + '---|' * len(metric_names)]
        for name, d in comps.items():
            lines.append(f'| {name} | ' + ' | '.join(_fmt(d[m]) for m in metric_names) + ' |')
        lines.append('')
        # Q1 geometry: per-tap similarity of members and independent anchors to the anchor.
        geo = {}
        names = list(WALKS[kind]) + ['independent']
        for name in names:
            per_tap = []
            for tap in range(ARCH['depth'] + 1):
                def get(x, tap=tap, name=name, field='cka'):
                    keys = ([k for k in x['diagnostics'] if k.startswith('independent/')]
                            if name == 'independent' else _member_keys(x['diagnostics'], name))
                    if not keys:
                        raise KeyError(name)
                    return float(np.mean([x['diagnostics'][k]['taps'][tap][field] for k in keys]))
                per_tap.append({'cka': mean_over(r, get),
                                'affine_r2': mean_over(r, lambda x, g=get: g(x, field='affine_r2')),
                                'affine_r2_reverse': mean_over(
                                    r, lambda x, g=get: g(x, field='affine_r2_reverse'))})
            def scalar(x, field, name=name):
                keys = ([k for k in x['diagnostics'] if k.startswith('independent/')]
                        if name == 'independent' else _member_keys(x['diagnostics'], name))
                if not keys:
                    raise KeyError(name)
                return float(np.mean([x['diagnostics'][k][field] for k in keys]))
            entry = {'taps': per_tap,
                     'output_mse': mean_over(r, lambda x: scalar(x, 'output_mse')),
                     'novelty_final': mean_over(r, lambda x: scalar(x, 'novelty_final'))}
            if kind == 'supervised':
                entry['source_agreement'] = mean_over(r, lambda x: scalar(x, 'source_agreement'))
            if name != 'independent':
                entry['min_head_sv'] = mean_over(r, lambda x, name=name: float(np.mean(
                    [min(x['diagnostics'][k]['head_singular_values'])
                     for k in _member_keys(x['diagnostics'], name)])))
            geo[name] = entry
        geo['anchor_min_head_sv'] = mean_over(r, lambda x: min(x['diagnostics']['anchor/head_singular_values']))
        summary[f'geometry_{prefix}'] = geo
        taps = ARCH['depth'] + 1
        lines += [f'## Anchor {prefix}: similarity to the anchor at step {STEPS} (held-out rows)', '',
                  '| walk | ' + ' | '.join(f'CKA t{i}' for i in range(taps)) + ' | '
                  + ' | '.join(f'affine R² t{i}' for i in range(taps))
                  + ' | out-of-sample novelty | held-out output MSE | source agreement | min head sv |',
                  '|---|' + '---|' * (2 * taps + 4)]
        for name in names:
            e = geo[name]
            lines.append(f'| {name} | ' + ' | '.join(_fmt_level(t['cka']) for t in e['taps']) + ' | '
                         + ' | '.join(_fmt_level(t['affine_r2']) for t in e['taps']) + ' | '
                         + f'{_fmt_level(e["novelty_final"])} | {_fmt_level(e["output_mse"], 4)} | '
                         + f'{_fmt_level(e["source_agreement"]) if "source_agreement" in e else ""} | '
                         + f'{_fmt_level(e["min_head_sv"]) if "min_head_sv" in e else ""} |')
        lines += ['', f'Anchor head smallest singular value: {_fmt_level(geo["anchor_min_head_sv"])}', '']
        # Drift-indexed fronts for single walks.
        fronts = {}
        for name, (spec, _, members) in WALKS[kind].items():
            if members != 1:
                continue
            fr = []
            for step in CHECKPOINTS:
                key = f'{name}/m0/s{step}'
                row = {'step': step,
                       'output_mse': mean_over(r, lambda x, key=key: x['diagnostics'][key]['output_mse']),
                       'affine_r2_final': mean_over(r, lambda x, key=key: x['diagnostics'][key]['taps'][-1]['affine_r2'])}
                sname = f'{name}@{step}'
                for m in metric_names:
                    row[m] = paired(r, sname, 'anchor', m)
                fr.append(row)
            fronts[name] = fr
        summary[f'fronts_{prefix}'] = fronts
        lines += [f'## Anchor {prefix}: fronts (member alone minus anchor, points; ridge tasks, full and l64)', '',
                  '| walk | step | held-out output MSE | affine R² final | s2 full | s2 l64 | s3 full | s3 l64 | s2s3 full | s2s3 l64 |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for name, fr in fronts.items():
            for row in fr:
                lines.append(f'| {name} | {row["step"]} | {_fmt_level(row["output_mse"], 4)} | '
                             f'{_fmt_level(row["affine_r2_final"])} | ' + ' | '.join(
                                 (_fmt(row[f'{t}/{b}']) if f'{t}/{b}' in row else 'n/a') for t in ('s2', 's3', 's2s3') for b in ('full', 'l64')) + ' |')
        lines.append('')
        # Walk mechanics.
        mech = {}
        for name, d in walks.get(kind, {}).items():
            mech[name] = {f: float(np.mean([np.mean(v[f]) for v in d.values()]))
                          for f in ('wall_seconds', 'accepted_fraction', 'mean_cg_residual',
                                    'mean_step_size', 'objective_decreased_fraction')}
            mech[name]['seeds'] = len(d)
        summary[f'walks_{prefix}'] = mech
        lines += [f'## Anchor {prefix}: walk mechanics (mean over seeds and members)', '',
                  '| walk | seeds | wall s per member | accepted | CG rel. residual | step size | objective decreased |',
                  '|---|---|---|---|---|---|---|']
        for name, m in mech.items():
            lines.append(f'| {name} | {m["seeds"]} | {m["wall_seconds"]:.0f} | {m["accepted_fraction"]:.3f} | '
                         f'{m["mean_cg_residual"]:.3f} | {m["mean_step_size"]:.3f} | '
                         f'{m["objective_decreased_fraction"]:.3f} |')
        lines.append('')
    lines += ['## Anchors', '', '| name | train s | held-out source accuracy |', '|---|---|---|']
    for name, a in sorted(summary['anchors'].items()):
        lines.append(f'| {name} | {a["train_seconds"]:.0f} | {a["heldout_source_accuracy"]:.3f} |')
    (out / 'summary.json').write_text(json.dumps(summary, default=float))
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')
    return summary


def _run(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers) as pool:
        return list(pool.imap_unordered(fn, jobs))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('anchors', 'walks', 'probe', 'analyze'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    ap.add_argument('--runs', default=str(RUNS))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.stage == 'anchors':
        for info in _run(anchor_unit, anchor_jobs(a.runs, a.seeds), a.workers):
            print(json.dumps(info), flush=True)
    elif a.stage == 'walks':
        for info in _run(walk_unit, walk_jobs(a.runs, a.seeds), a.workers):
            print(json.dumps(info), flush=True)
    elif a.stage == 'probe':
        # Supervised (A) units are the longest; start them first.
        jobs = [(s, k, a.runs, p) for k in WALKS for s in a.seeds for p in range(PROBE_PARTS)]
        for info in _run(probe_unit, jobs, a.workers):
            print(json.dumps(info), flush=True)
        for k in WALKS:
            for s in a.seeds:
                merge_probe_parts(a.runs, s, k)
    else:
        analyze(a.runs, a.out, a.seeds)


if __name__ == '__main__':
    main()
