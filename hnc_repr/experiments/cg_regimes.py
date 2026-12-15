"""F1: reconcile the CG-steps conflict between E4 and E2 (solver regime map).

E4 found that 50 CG steps (instead of 12) raise held-out novelty; E2 found that
50 CG steps lower both drift and probe gain. This driver

* ``reproduce``: reruns both original cells with their own code paths
  (``solver_bench.run_setting`` and ``h2_pareto.build_hnc``) and stores the
  paired CG-50 minus CG-12 effects next to the committed numbers;
* ``run``: sweeps cg_steps x step size x tolerance x continuation steps for the
  residual and logdet objectives, logging solver diagnostics, drift, in- and
  out-of-sample novelty and nested-tuned probe accuracy (full and 64 labels),
  plus the standard controls (anchor, raw, raw + anchor, duplicated anchor,
  independent ensemble, wider anchor) on the same probe splits;
* ``analyze``: regime map (CG-50 over CG-12 ratios per cell), comparisons at
  matched held-out drift along per-seed fronts, plots and ``summary.json``.

Usage:
    python -m hnc_repr.experiments.cg_regimes reproduce --out results/f1_cg_regimes
    python -m hnc_repr.experiments.cg_regimes run --out results/f1_cg_regimes --workers 4
    python -m hnc_repr.experiments.cg_regimes analyze --out results/f1_cg_regimes
    python -m hnc_repr.experiments.cg_regimes scaling --out results/f1_cg_regimes
"""
import argparse
import itertools
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from ..core import continuation_step
from ..evaluation import tuned_probe
from ..objectives import residual_novelty, logdet_gain
from ..tabular import pretrain, functional_model
from . import h2_pareto, solver_bench
from .h1_sweep import wide_shape
from .h2_pareto import Context, DEFAULTS, ci95

CG_STEPS = (12, 25, 50, 100)
STEP_SIZES = (0.05, 0.1, 0.2)
TOLERANCES = (1e-4, 1e-3, 1e-2)
CONTINUATION_STEPS = (10, 40)
OBJECTIVES = ('residual', 'logdet')
DATASETS = ('synthetic', 'breast-cancer')
BANKS = (2, 4)
# CG budgets run only at the shorter continuation length (grid pruning, see REPORT.md).
SHORT_ONLY_CG = (25, 100)


# ---------------------------------------------------------------- probes

def tuned_scores(ctx, blocks):
    """Nested-tuned probe accuracy, averaged over the E2 resplits of the probe pool."""
    out = {}
    budget = f"l{ctx.cfg['label_budget']}"
    for name, which in (('full', 0), (budget, 2)):
        accs = []
        for split in ctx.splits:
            tr, te = split[which], split[1]
            accs.append(tuned_probe([b[tr] for b in blocks], [b[te] for b in blocks],
                                    ctx.probe_y[tr], ctx.probe_y[te], seed=ctx.seed)['accuracy'])
        out[name] = float(np.mean(accs))
    return out


# ---------------------------------------------------------------- HNC chain

def build_chain(ctx, objective_name, cg_steps, step_size, tolerance, steps):
    """Sequential members as in ``h2_pareto.build_hnc``, with ``diagnostics=True``."""
    cfg, run = ctx.cfg, ctx.run
    gen = ctx.generator()
    members, member_logs = [ctx.t0], []
    output = lambda v: run(v, ctx.sx)[0]  # noqa: E731
    for i in range(cfg['members']):
        start = time.perf_counter()
        with torch.no_grad():
            existing = torch.cat([run(t, ctx.steer)[1] for t in members], dim=1)

        def objective(t, existing=existing):
            z = run(t, ctx.steer)[1]
            if objective_name == 'logdet':
                return logdet_gain(z, existing)
            return residual_novelty(z, existing)
        t, logs = ctx.t0.clone(), []
        for s in range(steps):
            t, info = continuation_step(t, output, ctx.teacher, None if s == 0 else objective,
                                        damping=cfg['damping'], step_size=step_size,
                                        cg_steps=cg_steps, tolerance=tolerance, generator=gen,
                                        diagnostics=True)
            logs.append({k: v for k, v in info.items() if not isinstance(v, torch.Tensor)})
        wall = time.perf_counter() - start
        steered = logs[1:] or logs
        metrics = ctx.endpoint_metrics(run, t, [(run, p) for p in members])
        member_logs.append(dict(
            member=i + 1, wall_time=wall,
            accepted_steps=int(sum(l['accepted'] for l in logs)),
            full_steps=int(sum(l['accepted'] and l['backtracks'] == 0 for l in logs)),
            mean_accepted_step=float(np.mean([l['step_size'] for l in logs])),
            cg_relative_residual=float(np.median([l['cg_relative_residual'] for l in logs])),
            cg_relative_residual_steered=float(np.median([l['cg_relative_residual'] for l in steered])),
            projected_cosine=float(np.mean([l['projected_cosine'] for l in steered])),
            restore_iterations=float(np.mean([l['restore_iterations'] for l in logs])),
            backtracks=float(np.mean([l['backtracks'] for l in logs])),
            solver_time=float(sum(l['wall_time'] for l in logs)),
            **metrics))
        members.append(t)
    return members[1:], member_logs


def configs(cg_steps):
    lengths = CONTINUATION_STEPS[:1] if cg_steps in SHORT_ONLY_CG else CONTINUATION_STEPS
    return [dict(cg_steps=cg_steps, step_size=s, tolerance=t, steps=n)
            for n, s, t in itertools.product(lengths, STEP_SIZES, TOLERANCES)]


def run_unit(args):
    dataset, seed, objective, cg_steps, out = args
    path = Path(out) / 'raw' / f'{dataset}_s{seed}_{objective}_cg{cg_steps}.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    ctx = Context(dataset, seed, dict(DEFAULTS))
    records = []
    for config in configs(cg_steps):
        members, logs = build_chain(ctx, objective, **config)
        feats = [ctx.features(ctx.run, t) for t in members]
        banks = {str(k): tuned_scores(ctx, [ctx.anchor_feats] + feats[:k]) for k in BANKS}
        records.append(dict(config=config, members=logs, banks=banks))
    result = dict(dataset=dataset, seed=seed, objective=objective, cg_steps=cg_steps,
                  cfg=ctx.cfg, records=records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


def control_unit(args):
    dataset, seed, out = args
    path = Path(out) / 'raw' / f'{dataset}_s{seed}_controls.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    ctx = Context(dataset, seed, dict(DEFAULTS))
    cfg, a = ctx.cfg, ctx.anchor_feats
    raw = ctx.probe_x.numpy()
    scores = {'anchor': tuned_scores(ctx, [a]), 'raw': tuned_scores(ctx, [raw]),
              'raw+anchor': tuned_scores(ctx, [raw, a])}
    indep, timing = [], {'anchor_pretrain_s': ctx.pretrain_time}
    for i in range(max(BANKS)):
        start = time.perf_counter()
        model = pretrain(ctx.pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'],
                         seed + i + 100, cfg['corruption'])
        timing[f'independent_{i + 1}_s'] = time.perf_counter() - start
        theta, run = functional_model(model)
        indep.append(ctx.features(run, theta))
    for k in BANKS:
        scores[f'duplicate/{k}'] = tuned_scores(ctx, [a] * (k + 1))
        scores[f'independent/{k}'] = tuned_scores(ctx, [a] + indep[:k])
        width, emb = wide_shape(k, cfg)
        wide = pretrain(ctx.pool, width, emb, cfg['pretrain_steps'], seed + 1000 + k, cfg['corruption'])
        theta, run = functional_model(wide)
        scores[f'wide/{k}'] = tuned_scores(ctx, [ctx.features(run, theta)])
    result = dict(dataset=dataset, seed=seed, scores=scores, timing=timing)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


def unit(args):
    torch.set_num_threads(1)
    return control_unit(args) if len(args) == 3 else run_unit(args)


# ---------------------------------------------------------------- reproduction

def reproduce_e4(dataset, seed):
    """E4's cell: fixed damping 1e-3, residual, 2 members x 10 steps, step 0.1, tol 1e-4."""
    data = solver_bench.prepare(dataset, seed, 64, 16, 300, 256, 0.3)
    setting = dict(kind='fixed', value=1e-3, precondition=None)
    out = {}
    for cg_steps in (12, 50):
        s = solver_bench.run_setting(data, setting, 'residual', seed, 10, 2, 0.1, cg_steps, 1e-4, 8)['summary']
        out[cg_steps] = {k: s[k] for k in ('heldout_teacher_mse', 'heldout_novelty', 'insample_novelty',
                                           'cg_relative_residual', 'accepted_rate', 'projected_cosine',
                                           'backtracks')}
    return out


def reproduce_e2(dataset, seed, method):
    """E2's CG-50 cell: 4 members x 10 steps, step 0.2, tol 1e-2, fixed-C probe (as committed)."""
    out = {}
    for cg_steps in (12, 50):
        cfg = dict(DEFAULTS, cg_steps=cg_steps)
        ctx = Context(dataset, seed, cfg)
        members, logs = h2_pareto.build_hnc(ctx, method, 1e-2, 0.2)
        feats = [ctx.features(r, t) for r, t in members]
        acc = ctx.probe_scores([ctx.anchor_feats] + feats)
        anchor = ctx.probe_scores([ctx.anchor_feats])
        out[cg_steps] = dict(
            heldout_teacher_mse=float(np.mean([m['heldout_teacher_mse'] for m in logs])),
            novelty_out_of_sample=float(np.mean([m['novelty_out_of_sample'] for m in logs])),
            novelty_holdout_only=float(np.mean([m['novelty_holdout_only'] for m in logs])),
            novelty_in_sample=float(np.mean([m['novelty_in_sample'] for m in logs])),
            gain_full=acc['full'] - anchor['full'], gain_l64=acc['l64'] - anchor['l64'])
    return out


def committed_e4(dataset, seed, root='results/e4_solver'):
    out = {}
    for cg, folder in ((12, 'raw_w64'), (50, 'raw_cg50')):
        p = Path(root) / folder / f'{dataset}_w64_s{seed}.json'
        if p.exists():
            s = json.loads(p.read_text())['runs']['residual|fixed=0.001']['summary']
            out[cg] = dict(heldout_teacher_mse=s['heldout_teacher_mse'], heldout_novelty=s['heldout_novelty'])
    return out


def committed_e2(dataset, seed, method, root='results/e2_h2_pareto'):
    out = {}
    for cg, folder in ((12, ''), (50, 'cg50')):
        p = Path(root) / folder / 'raw' / f'{dataset}_s{seed}_{method}.json'
        if not p.exists():
            continue
        u = json.loads(p.read_text())
        for r in u['records']:
            if r['config'] == dict(tolerance=1e-2, step_size=0.2):
                ms = r['members']
                out[cg] = dict(heldout_teacher_mse=float(np.mean([m['heldout_teacher_mse'] for m in ms])),
                               novelty_out_of_sample=float(np.mean([m['novelty_out_of_sample'] for m in ms])),
                               gain_full=r['banks']['4']['full'] - u['anchor']['full'],
                               gain_l64=r['banks']['4']['l64'] - u['anchor']['l64'])
    return out


def reproduce_job(args):
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    kind, dataset, seed, method = args
    if kind == 'e4':
        return dict(kind=kind, dataset=dataset, seed=seed, method='residual',
                    rerun=reproduce_e4(dataset, seed), committed=committed_e4(dataset, seed))
    return dict(kind=kind, dataset=dataset, seed=seed, method=method,
                rerun=reproduce_e2(dataset, seed, method), committed=committed_e2(dataset, seed, method))


def summarise_reproduction(rows):
    table = []
    for kind, dataset, method in sorted({(r['kind'], r['dataset'], r['method']) for r in rows}):
        rs = [r for r in rows if (r['kind'], r['dataset'], r['method']) == (kind, dataset, method)]
        entry = dict(kind=kind, dataset=dataset, method=method, seeds=len(rs))
        for key in rs[0]['rerun'][12]:
            hi = [r['rerun'][50][key] for r in rs]
            lo = [r['rerun'][12][key] for r in rs]
            entry[key] = dict(cg12=ci95(lo), cg50=ci95(hi), diff=ci95(np.subtract(hi, lo)))
            if key in rs[0]['committed'].get(12, {}):
                c_lo = [r['committed'][12][key] for r in rs]
                c_hi = [r['committed'][50][key] for r in rs]
                entry[key]['committed_diff'] = ci95(np.subtract(c_hi, c_lo))
        table.append(entry)
    return table


# ---------------------------------------------------------------- probe sensitivity

SCALES = (1.0, 0.3, 0.1, 0.01)


def scaling_job(args):
    """Shrink each member toward the anchor, z_a + eps (z_m - z_a), and re-probe.

    If the tuned-probe gain survives only at eps = 1 and needs the largest C, the
    probe is reading small member-minus-anchor differences, not drift-sized changes.
    """
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    dataset, seed, objective, cg_steps, step_size, tolerance, steps = args
    ctx = Context(dataset, seed, dict(DEFAULTS))
    members, logs = build_chain(ctx, objective, cg_steps, step_size, tolerance, steps)
    a = ctx.anchor_feats
    feats = [ctx.features(ctx.run, t) for t in members]
    out = dict(dataset=dataset, seed=seed, objective=objective, cg_steps=cg_steps, step_size=step_size,
               tolerance=tolerance, steps=steps,
               heldout_teacher_mse=float(np.mean([m['heldout_teacher_mse'] for m in logs])),
               relative_embedding_change=float(np.mean([np.linalg.norm(f - a) / np.linalg.norm(a) for f in feats])),
               scores={})

    def score(blocks):
        accs, cs = [], []
        for split in ctx.splits:
            tr, te = split[0], split[1]
            r = tuned_probe([b[tr] for b in blocks], [b[te] for b in blocks], ctx.probe_y[tr], ctx.probe_y[te],
                            seed=seed)
            accs.append(r['accuracy']); cs.append(r['c'])
        return dict(full=float(np.mean(accs)), median_c=float(np.median(cs)))
    out['scores']['anchor'] = score([a])
    for eps in SCALES:
        out['scores'][f'{eps:g}'] = score([a] + [a + eps * (f - a) for f in feats])
    return out


# ---------------------------------------------------------------- analysis

def load_rows(out):
    """One row per (dataset, objective, cg, config, bank k, seed)."""
    rows, controls = [], {}
    for p in sorted((Path(out) / 'raw').glob('*.json')):
        u = json.loads(p.read_text())
        if 'scores' in u:
            controls[(u['dataset'], u['seed'])] = u['scores']
    for p in sorted((Path(out) / 'raw').glob('*_cg*.json')):
        u = json.loads(p.read_text())
        ctrl = controls.get((u['dataset'], u['seed']))
        for rec in u['records']:
            c = rec['config']
            for k, scores in rec['banks'].items():
                ms = rec['members'][:int(k)]
                row = dict(dataset=u['dataset'], seed=u['seed'], objective=u['objective'], k=int(k),
                           cg=c['cg_steps'], step_size=c['step_size'], tolerance=c['tolerance'],
                           steps=c['steps'], **{f'acc_{b}': v for b, v in scores.items()})
                for key in ('heldout_teacher_mse', 'novelty_in_sample', 'novelty_out_of_sample',
                            'novelty_holdout_only', 'accepted_steps', 'full_steps', 'mean_accepted_step',
                            'cg_relative_residual', 'cg_relative_residual_steered', 'projected_cosine',
                            'restore_iterations', 'backtracks', 'solver_time', 'relative_weight_distance'):
                    row[key] = float(np.mean([m[key] for m in ms]))
                if ctrl is not None:
                    for b in scores:
                        row[f'gain_{b}'] = scores[b] - ctrl['anchor'][b]
                        row[f'vs_dup_{b}'] = scores[b] - ctrl[f'duplicate/{k}'][b]
                        row[f'vs_indep_{b}'] = scores[b] - ctrl[f'independent/{k}'][b]
                        row[f'vs_wide_{b}'] = scores[b] - ctrl[f'wide/{k}'][b]
                rows.append(row)
    return rows, controls


METRICS = ('heldout_teacher_mse', 'novelty_out_of_sample', 'novelty_in_sample', 'gain_full', 'gain_l64')


def regime_map(rows, hi=50, lo=12):
    """Per cell (dataset, objective, k, steps, step size, tolerance): CG-hi versus CG-lo, paired by seed."""
    index = {(r['dataset'], r['objective'], r['k'], r['steps'], r['step_size'], r['tolerance'],
              r['cg'], r['seed']): r for r in rows}
    cells = sorted({key[:6] for key in index if key[6] == hi})
    out = []
    for cell in cells:
        pairs = [(index[cell + (hi, s)], index[cell + (lo, s)]) for s in range(100)
                 if cell + (hi, s) in index and cell + (lo, s) in index]
        if len(pairs) < 2:
            continue
        e = dict(zip(('dataset', 'objective', 'k', 'steps', 'step_size', 'tolerance'), cell), seeds=len(pairs))
        for m in ('heldout_teacher_mse', 'novelty_out_of_sample', 'novelty_in_sample'):
            e[f'log_ratio_{m}'] = ci95([np.log(a[m] / b[m]) for a, b in pairs])
        e['log_ratio_novelty_per_drift'] = ci95([np.log(a['novelty_out_of_sample'] / a['heldout_teacher_mse'])
                                                 - np.log(b['novelty_out_of_sample'] / b['heldout_teacher_mse'])
                                                 for a, b in pairs])
        for m in ('gain_full', 'gain_l64'):
            if m in pairs[0][0]:
                e[f'diff_{m}'] = ci95([a[m] - b[m] for a, b in pairs])
        for m in ('full_steps', 'accepted_steps', 'mean_accepted_step', 'cg_relative_residual_steered',
                  'projected_cosine', 'backtracks'):
            e[f'{m}_lo'] = float(np.mean([b[m] for _, b in pairs]))
            e[f'{m}_hi'] = float(np.mean([a[m] for a, _ in pairs]))
        e['drift_lo'] = float(np.mean([b['heldout_teacher_mse'] for _, b in pairs]))
        e['drift_hi'] = float(np.mean([a['heldout_teacher_mse'] for a, _ in pairs]))
        dn, dd = e['log_ratio_novelty_out_of_sample'][0], e['log_ratio_heldout_teacher_mse'][0]
        e['regime'] = ('E4-like (both rise)' if dn > 0 and dd > 0 else
                       'E2-like (both fall)' if dn < 0 and dd < 0 else 'mixed')
        out.append(e)
    return out


def upper_front(points):
    """Monotone upper envelope of (log drift, value) points: best value at or below each drift."""
    pts = sorted(points)
    xs, ys, best = [], [], -np.inf
    for x, y in pts:
        best = max(best, y)
        xs.append(x); ys.append(best)
    return np.array(xs), np.array(ys)


def front_value(front, x):
    xs, ys = front
    if x < xs[0] or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


def matched_drift(rows, metric, cgs=(12, 50), grid=None, steps=None):
    """Per seed, build the front of ``metric`` against log drift for each CG budget over all
    (step size, tolerance, continuation steps) configs, interpolate on a shared drift grid and
    pair CG budgets by seed. Only drift values inside both fronts' ranges are compared."""
    groups = {}
    for r in rows:
        if r['cg'] not in cgs or metric not in r or (steps is not None and r['steps'] != steps):
            continue
        groups.setdefault((r['dataset'], r['objective'], r['k'], r['seed'], r['cg']), []).append(
            (np.log10(r['heldout_teacher_mse']), r[metric]))
    out = []
    for dataset, objective, k in sorted({g[:3] for g in groups}):
        seeds = sorted({g[3] for g in groups if g[:3] == (dataset, objective, k)})
        fronts = {(s, c): upper_front(groups[(dataset, objective, k, s, c)]) for s in seeds for c in cgs
                  if (dataset, objective, k, s, c) in groups}
        xs = grid if grid is not None else np.arange(-5, -0.9, 0.5)
        for x in xs:
            diffs, vals = [], {c: [] for c in cgs}
            for s in seeds:
                v = [front_value(fronts[(s, c)], x) if (s, c) in fronts else None for c in cgs]
                if all(a is not None for a in v):
                    diffs.append(v[1] - v[0])
                    for c, a in zip(cgs, v):
                        vals[c].append(a)
            if len(diffs) >= 3:
                out.append(dict(dataset=dataset, objective=objective, k=k, log10_drift=float(x),
                                seeds=len(diffs), diff=ci95(diffs),
                                **{f'cg{c}': float(np.mean(vals[c])) for c in cgs}))
    return out


def summarise_cells(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['dataset'], r['objective'], r['k'], r['cg'], r['steps'], r['step_size'],
                           r['tolerance']), []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        e = dict(zip(('dataset', 'objective', 'k', 'cg', 'steps', 'step_size', 'tolerance'), key), seeds=len(rs))
        for m in rs[0]:
            if m in e or m == 'seed' or not isinstance(rs[0][m], float):
                continue
            e[m] = ci95([r[m] for r in rs])
        out.append(e)
    return out


def control_summary(controls):
    out = {}
    for dataset in sorted({d for d, _ in controls}):
        seeds = [s for d, s in controls if d == dataset]
        names = controls[(dataset, seeds[0])].keys()
        out[dataset] = {n: {b: ci95([controls[(dataset, s)][n][b] - controls[(dataset, s)]['anchor'][b]
                                     for s in seeds]) for b in controls[(dataset, seeds[0])][n]}
                        for n in names}
    return out


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = {12: '#d62728', 25: '#ff7f0e', 50: '#1f77b4', 100: '#2ca02c'}
    for metric, label in (('gain_full', 'probe gain over anchor, full labels (points)'),
                          ('gain_l64', 'probe gain over anchor, 64 labels (points)'),
                          ('novelty_out_of_sample', 'out-of-sample residual novelty')):
        datasets, objectives = sorted({r['dataset'] for r in rows}), sorted({r['objective'] for r in rows})
        fig, axes = plt.subplots(len(datasets), len(objectives), figsize=(6 * len(objectives), 4.5 * len(datasets)),
                                 squeeze=False)
        for i, d in enumerate(datasets):
            for j, o in enumerate(objectives):
                ax = axes[i][j]
                groups = {}
                for r in rows:
                    if r['dataset'] == d and r['objective'] == o and r['k'] == 4 and metric in r:
                        groups.setdefault((r['cg'], r['steps'], r['step_size'], r['tolerance']), []).append(r)
                for (cg, steps, s, t), rs in groups.items():
                    x = np.mean([r['heldout_teacher_mse'] for r in rs])
                    y = np.mean([r[metric] for r in rs]) * (100 if metric.startswith('gain') else 1)
                    ax.scatter(x, y, c=colours[cg], marker='o' if steps == 10 else '^', s=18 + 120 * s,
                               alpha=.8, edgecolors='none')
                for cg, colour in colours.items():
                    pts = [(np.mean([r['heldout_teacher_mse'] for r in rs]),
                            np.mean([r[metric] for r in rs]) * (100 if metric.startswith('gain') else 1))
                           for (c, *_), rs in groups.items() if c == cg]
                    if pts:
                        xs, ys = upper_front([(np.log10(a), b) for a, b in pts])
                        ax.plot(10 ** xs, ys, c=colour, lw=1.2, label=f'CG {cg}')
                ax.set_xscale('log')
                if metric.startswith('novelty'):
                    ax.set_yscale('log')
                ax.set_title(f'{d}, {o}, 4 members')
                ax.set_xlabel('held-out teacher MSE (drift)')
                ax.set_ylabel(label)
                ax.grid(alpha=.3)
                ax.legend(fontsize=8, title='circle 10 steps, triangle 40;\nsize = step size', title_fontsize=7)
        fig.tight_layout()
        fig.savefig(Path(out) / f'front_{metric}.png', dpi=110)
        plt.close(fig)


def fmt(ci, scale=1.0, digits=2):
    m, h = ci
    return f'{m * scale:+.{digits}f} ± {h * scale:.{digits}f}'


def write_tables(summary, out):
    lines = ['# F1 tables (generated by `cg_regimes analyze`)', '']
    lines += ['## Regime map: CG 50 versus CG 12, paired by seed, 4 members', '',
              'Ratios are exp(mean log ratio) with the 95% interval of the log ratio converted to a factor. '
              'Gain differences are in accuracy points (tuned probe).', '',
              '| dataset | objective | steps | step | tol | drift ratio | novelty ratio (oos) | novelty/drift ratio '
              '| Δgain full | Δgain 64 | full-size steps 12→50 | CG residual 12→50 | regime |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']

    def ratio(ci):
        return f'{np.exp(ci[0]):.2f} [{np.exp(ci[0] - ci[1]):.2f}, {np.exp(ci[0] + ci[1]):.2f}]'
    for e in summary['regime_map_cg50']:
        if e['k'] != 4:
            continue
        lines.append(f"| {e['dataset']} | {e['objective']} | {e['steps']} | {e['step_size']:g} | {e['tolerance']:g} "
                     f"| {ratio(e['log_ratio_heldout_teacher_mse'])} | {ratio(e['log_ratio_novelty_out_of_sample'])} "
                     f"| {ratio(e['log_ratio_novelty_per_drift'])} | {fmt(e['diff_gain_full'], 100)} "
                     f"| {fmt(e['diff_gain_l64'], 100)} | {e['full_steps_lo']:.1f}→{e['full_steps_hi']:.1f} "
                     f"| {e['cg_relative_residual_steered_lo']:.2f}→{e['cg_relative_residual_steered_hi']:.2f} "
                     f"| {e['regime']} |")
    for metric, scale, name in (('novelty_out_of_sample', 1e3, 'out-of-sample novelty (x1e3)'),
                                ('gain_full', 100, 'probe gain, full labels (points)'),
                                ('gain_l64', 100, 'probe gain, 64 labels (points)'),
                                ('vs_dup_full', 100, 'minus duplicated anchor, full labels (points)'),
                                ('vs_indep_full', 100, 'minus independent ensemble, full labels (points)')):
        lines += ['', f'## Matched drift: CG 50 minus CG 12, {name}', '',
                  '| dataset | objective | k | log10 drift | seeds | CG 12 | CG 50 | difference |',
                  '|---|---|---|---|---|---|---|---|']
        for e in summary['matched_drift'][metric]:
            lines.append(f"| {e['dataset']} | {e['objective']} | {e['k']} | {e['log10_drift']:.1f} | {e['seeds']} "
                         f"| {e['cg12'] * scale:.2f} | {e['cg50'] * scale:.2f} | {fmt(e['diff'], scale)} |")
    lines += ['', '## Controls (tuned probe), minus anchor, points', '',
              '| dataset | control | full | 64 labels |', '|---|---|---|---|']
    for d, cs in summary['controls'].items():
        for n, v in cs.items():
            lines.append(f"| {d} | {n} | {fmt(v['full'], 100)} | {fmt(v['l64'], 100)} |")
    (Path(out) / 'tables.md').write_text('\n'.join(lines) + '\n')


def analyze(out):
    rows, controls = load_rows(out)
    summary = dict(
        cells=summarise_cells(rows),
        regime_map_cg50=regime_map(rows, 50, 12),
        regime_map_cg25=regime_map(rows, 25, 12),
        regime_map_cg100=regime_map(rows, 100, 12),
        matched_drift={m: matched_drift(rows, m) for m in
                       ('novelty_out_of_sample', 'gain_full', 'gain_l64', 'vs_dup_full', 'vs_indep_full',
                        'vs_dup_l64')},
        controls=control_summary(controls))
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    write_tables(summary, out)
    plot(rows, out)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['reproduce', 'run', 'analyze', 'scaling'])
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--datasets', nargs='+', default=list(DATASETS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--objectives', nargs='+', default=list(OBJECTIVES))
    p.add_argument('--cg-steps', nargs='+', type=int, default=list(CG_STEPS))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.command == 'analyze':
        analyze(out)
        return
    if a.command == 'scaling':
        jobs = [(d, s, 'residual', c, 0.05, 1e-4, 10) for d in a.datasets for s in a.seeds for c in (12, 50)]
        with Pool(a.workers) as pool:
            rows = pool.map(scaling_job, jobs)
        (out / 'probe_scaling.json').write_text(json.dumps(rows, indent=1))
        return
    if a.command == 'reproduce':
        jobs = [('e4', d, s, 'residual') for d in a.datasets for s in a.seeds]
        jobs += [('e2', d, s, m) for d in a.datasets for s in a.seeds for m in ('residual', 'logdet')]
        with Pool(a.workers) as pool:
            rows = pool.map(reproduce_job, jobs)
        (out / 'reproduce.json').write_text(json.dumps(dict(rows=rows, summary=summarise_reproduction(rows)),
                                                       indent=1, default=str))
        return
    jobs = [(d, s, out) for d in a.datasets for s in a.seeds]
    # Longest units first so the pool drains evenly.
    jobs += sorted([(d, s, o, c, out) for d in a.datasets for s in a.seeds for o in a.objectives
                    for c in a.cg_steps], key=lambda j: -j[3] * (1 if j[3] in SHORT_ONLY_CG else 5))
    with Pool(a.workers) as pool:
        for path in pool.imap_unordered(unit, jobs):
            print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
