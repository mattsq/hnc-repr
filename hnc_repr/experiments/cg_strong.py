"""G2: make CG converge on the strong anchor, then rerun F3 stage 2 there.

F3 found that with its selected large-table anchor (width 256, MLP heads, up to
10,000 pretraining steps) 50 CG steps leave the damped projection unsolved on
abalone, california-housing and diamonds (mean relative residual 2.4 to 3.4).
This driver

1. ``diagnose``: rebuilds F3's stage 2 anchors (same recipe, seeds, steering
   rows and frozen corruption) on those three tables plus ``synthetic`` and
   ``adult`` as converging references, estimates the Gauss–Newton spectrum
   (Lanczos), and solves the damped projection for three realistic ascent
   directions under a grid of solver settings, recording the CG residual path,
   the true residual, the cost and the curvature of the projected direction;
2. ``select``: picks the cheapest setting whose mean relative residual is below
   0.3 on all three problem tables;
3. ``stage2``: reruns F3 stage 2 on the three problem tables with F3's solver
   and with the converged one, on the same anchors and probe splits, adding
   more step sizes so that the two solvers can be compared at matched drift,
   and a random-direction bank as a control;
4. ``analyze``: writes ``summary.json`` and ``tables.md`` files.

Usage:
    python -m hnc_repr.experiments.cg_strong diagnose --workers 4
    python -m hnc_repr.experiments.cg_strong select
    python -m hnc_repr.experiments.cg_strong stage2 --workers 4
    python -m hnc_repr.experiments.cg_strong analyze
"""
import argparse
import json
import math
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..core import (_gn_operator, continuation_step, gauss_newton_diagonal, lanczos_spectrum,
                    projected_curvature, soft_project)
from ..objectives import logdet_gain, residual_novelty
from ..pretraining import PretrainConfig, pretrain_strong
from ..tabular import corrupt, functional_model
from .strong_anchor import Prober, _novelty, ci95, fmt, load_task, size_class

OUT = Path('results/g2_cg_strong')
CACHE = Path('runs/g2_cg_strong/anchors')
F3 = Path('results/f3_strong_anchor')
PROBLEM = ('abalone', 'california-housing', 'diamonds')
REFERENCE = ('synthetic', 'adult')
SEEDS = tuple(range(5))
F3_SETTING = dict(damping=1e-3, steering_size=256, corruption=0.3, steps=20, members=4,
                  tolerance=1e-3)
# Solver grid. 'fixed' damping is absolute; 'relative' multiplies the top eigenvalue.
DAMPINGS = (('fixed', 1e-3), ('fixed', 1e-2), ('fixed', 1e-1), ('relative', 1e-3), ('relative', 1e-2))
CG_STEPS = (50, 100, 200)
PRECONDITION = (None, 'jacobi')
REFERENCE_CG = 600           # CG steps for the reference solve at fixed damping 1e-3
LANCZOS = 80
CONVERGED = 0.3              # relative-residual threshold from the shared rules


def setting_key(kind, value, steps, precondition):
    return f"{kind}{value:g}_cg{steps}_{precondition or 'none'}"


# ------------------------------------------------------------------ anchors and steering rows

def build(table, seed, cache=CACHE):
    """F3 stage 2 anchor, steering inputs and teacher for one (table, seed).

    Mirrors ``strong_anchor.stage2_unit`` exactly (same recipe, seeds, row
    partitions and corruption draws), so anchors and steering rows are F3's.
    The pretrained anchor is cached under ``runs/`` (git-ignored).
    """
    task = load_task(table, seed)
    sel = json.loads((F3 / 'stage1' / 'selection.json').read_text())
    recipe = PretrainConfig(**sel[size_class(task['rows'])]['config'])
    parts, x = task['parts'], task['x']
    cfg = F3_SETTING
    pool, steer, hold = x[parts[0]], x[parts[1]][:cfg['steering_size']], x[parts[2]]
    gen = torch.Generator().manual_seed(seed + 42)
    sc, _ = corrupt(steer, pool, cfg['corruption'], gen)
    hc, _ = corrupt(hold, pool, cfg['corruption'], gen)
    path = Path(cache) / f'{table}_s{seed}.pt'
    start = time.perf_counter()
    if path.exists():
        anchor = torch.load(path, weights_only=False)
        anchor_time = None
    else:
        anchor, _ = pretrain_strong(pool, recipe, seed=seed)
        anchor_time = time.perf_counter() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(anchor, path)
    t0, run = functional_model(anchor)
    sx, hx = torch.cat([steer, sc]), torch.cat([hold, hc])
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
    return dict(task=task, recipe=recipe, anchor=anchor, anchor_time=anchor_time, t0=t0, run=run,
                pool=pool, steer=steer, hold=hold, sx=sx, hx=hx, teacher=teacher,
                hold_teacher=hold_teacher, gen_state=gen.get_state())


def objective_for(name, run, steer, existing):
    def objective(t):
        z = run(t, steer)[1]
        return logdet_gain(z, existing) if name == 'logdet' else residual_novelty(z, existing)
    return objective


# ------------------------------------------------------------------ diagnose

def _true_residual(gv, d, b, damping):
    return float((b - (d + gv(d).detach() / damping)).norm() / b.norm())


def diagnose_unit(args):
    table, seed, out = args
    path = Path(out) / 'diagnose' / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    b = build(table, seed)
    t0, run, sx, steer = b['t0'], b['run'], b['sx'], b['steer']
    output = lambda v: run(v, sx)[0]  # noqa: E731
    gen = torch.Generator().manual_seed(seed + 9001)
    # Spectrum of G at the anchor.
    start = time.perf_counter()
    ritz, trace = lanczos_spectrum(output, t0, LANCZOS, gen)
    lanczos_time = time.perf_counter() - start
    ritz = ritz.numpy()
    top = float(ritz[-1])
    # Matrix-vector product cost.
    _, _, gv = _gn_operator(output, t0)
    v = torch.randn(t0.shape, generator=gen)
    start = time.perf_counter()
    for _ in range(10):
        gv(v)
    matvec_time = (time.perf_counter() - start) / 10
    # Three ascent directions along F3's first residual member: the random first
    # step at the anchor, then the residual-novelty gradient after 1 and 2 steps.
    g = torch.Generator()
    g.set_state(b['gen_state'].clone())
    with torch.no_grad():
        existing = run(t0, steer)[1]
    objective = objective_for('residual', run, steer, existing)
    points, directions = [t0], [torch.randn(t0.shape, generator=g)]
    t = t0.clone()
    restoration = []
    for s in range(2):
        t, info = continuation_step(t, output, b['teacher'], None if s == 0 else objective,
                                    damping=1e-3, step_size=0.1, cg_steps=50, tolerance=1e-3,
                                    generator=g, diagnostics=True)
        restoration.append({k: info.get(k) for k in ('accepted', 'restore_iterations', 'backtracks',
                                                     'line_search_halvings', 'cg_relative_residual')})
        points.append(t)
        directions.append(torch.func.grad(objective)(t).detach())
    solves = []
    for i, (theta, direction) in enumerate(zip(points, directions)):
        _, _, gv_i = _gn_operator(output, theta)
        lam_i = top if i == 0 else lanczos_spectrum(output, theta, 30, gen)[0][-1].item()
        ref_info = {}
        ref = soft_project(output, theta, direction, 1e-3, REFERENCE_CG, info=ref_info, rtol=0.0)
        entry = dict(direction=i, top_eigenvalue=lam_i,
                     gradient_curvature=projected_curvature(output, theta, direction),
                     reference=dict(relative_residual=ref_info['cg_relative_residual'],
                                    true_residual=_true_residual(gv_i, ref, direction, 1e-3),
                                    curvature=projected_curvature(output, theta, ref)),
                     settings={})
        diag = None
        for kind, value in DAMPINGS:
            damping = value if kind == 'fixed' else value * lam_i
            for pre in PRECONDITION:
                if pre == 'jacobi' and diag is None:
                    start = time.perf_counter()
                    diag = gauss_newton_diagonal(output, theta, 4, gen)
                    diag_time = time.perf_counter() - start
                for steps in CG_STEPS:
                    info = {}
                    start = time.perf_counter()
                    d = soft_project(output, theta, direction, damping, steps,
                                     preconditioner=diag if pre else None, info=info, rtol=0.0,
                                     history=True)
                    wall = time.perf_counter() - start + (diag_time if pre else 0.0)
                    hist = np.array(info['cg_residual_history'])
                    finite = bool(torch.isfinite(d).all())
                    entry['settings'][setting_key(kind, value, steps, pre)] = dict(
                        damping=damping, relative_residual=info['cg_relative_residual'],
                        true_residual=_true_residual(gv_i, d, direction, damping) if finite else None,
                        max_residual=float(hist.max()), argmax_residual=int(hist.argmax()) + 1,
                        residual_at=dict((str(k), float(hist[k - 1])) for k in (10, 25, 50, 100, 200)
                                         if k <= len(hist)),
                        wall_time=wall,
                        curvature=projected_curvature(output, theta, d) if finite else None,
                        cosine_reference=float(d.dot(ref) / (d.norm() * ref.norm())) if finite else None,
                        cosine_gradient=float(d.dot(direction) / (d.norm() * direction.norm()))
                        if finite else None)
        solves.append(entry)
    q = np.quantile(ritz, (0.1, 0.25, 0.5, 0.75, 0.9))
    result = dict(table=table, seed=seed, rows=b['task']['rows'], parameters=int(t0.numel()),
                  outputs=int(b['teacher'].numel()), anchor_time=b['anchor_time'],
                  spectrum=dict(top=top, top5=[float(r) for r in ritz[-5:][::-1]],
                                ritz_quantiles=[float(v) for v in q], trace_estimate=trace,
                                mean_eigenvalue=trace / t0.numel(), lanczos_steps=len(ritz),
                                lanczos_time=lanczos_time,
                                condition_damped_1e3=1 + top / 1e-3),
                  matvec_time=matvec_time, restoration=restoration, solves=solves)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'diagnose {table} s{seed} done', flush=True)
    return str(path)


def _load(out, stage):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / stage / 'raw').glob('*.json'))]


def settings_table(units):
    """Per (table, setting): mean and max relative residual, mean wall time, curvature ratios."""
    rows = {}
    for u in units:
        for s in u['solves']:
            for key, v in s['settings'].items():
                r = rows.setdefault((u['table'], key), dict(res=[], true=[], wall=[], curv=[], cos=[],
                                                            peak=[], ref_curv=[]))
                r['res'].append(v['relative_residual'])
                r['true'].append(v['true_residual'] if v['true_residual'] is not None else np.inf)
                r['wall'].append(v['wall_time'])
                r['curv'].append((v['curvature'] or np.nan) / s['gradient_curvature'])
                r['ref_curv'].append(s['reference']['curvature'] / s['gradient_curvature'])
                r['cos'].append(v['cosine_reference'] if v['cosine_reference'] is not None else np.nan)
                r['peak'].append(v['max_residual'])
    out = {}
    for (table, key), r in rows.items():
        out.setdefault(key, {})[table] = dict(
            mean_residual=float(np.mean(r['res'])), max_residual=float(np.max(r['res'])),
            mean_true_residual=float(np.mean(r['true'])), mean_wall=float(np.mean(r['wall'])),
            curvature_ratio=float(np.nanmedian(r['curv'])),
            reference_curvature_ratio=float(np.median(r['ref_curv'])),
            cosine_reference=float(np.nanmean(r['cos'])), peak_residual=float(np.mean(r['peak'])))
    return out


def select(out=OUT):
    """Cheapest setting with mean relative residual below 0.3 on every problem table.

    Cost is the mean solve wall time over the problem tables. Also records the
    cheapest converging setting that keeps F3's fixed damping 1e-3 (the same
    projection F3 intended, only solved), used as the stage 2 solver.
    """
    units = _load(out, 'diagnose')
    table = settings_table(units)
    ok = {}
    for key, per in table.items():
        if all(t in per for t in PROBLEM):
            ok[key] = dict(converged=all(per[t]['mean_residual'] < CONVERGED for t in PROBLEM),
                           cost=float(np.mean([per[t]['mean_wall'] for t in PROBLEM])))
    conv = [k for k, v in ok.items() if v['converged']]
    cheapest = min(conv, key=lambda k: ok[k]['cost']) if conv else None
    fixed = [k for k in conv if k.startswith('fixed0.001_')]
    cheapest_fixed = min(fixed, key=lambda k: ok[k]['cost']) if fixed else None
    result = dict(threshold=CONVERGED, cheapest=cheapest, cheapest_same_damping=cheapest_fixed,
                  candidates=ok, table=table)
    path = Path(out) / 'diagnose' / 'selection.json'
    path.write_text(json.dumps(result, indent=1))
    return result


def parse_setting(key):
    """``fixed0.001_cg200_none`` -> solver keyword arguments for ``continuation_step``."""
    damp, steps, pre = key.split('_')
    kind = 'fixed' if damp.startswith('fixed') else 'relative'
    value = float(damp[len(kind):])
    kw = dict(cg_steps=int(steps[2:]), precondition=None if pre == 'none' else pre)
    if kind == 'fixed':
        kw['damping'] = value
    else:
        kw['relative_damping'] = value
    return kw


# ------------------------------------------------------------------ stage 2

STAGE2_CHAINS = (('residual', 0.05), ('residual', 0.1), ('residual', 0.2),
                 ('logdet', 0.1), ('logdet', 0.2), ('random', 0.1), ('random', 0.2))


def chain_key(name, step):
    return f'{name}@{step:g}'


def run_chain(b, name, step, solver, members=4, steps=20, tolerance=1e-3):
    """One HNC chain of ``members`` members (each steered against all earlier ones).

    ``name='random'`` takes a fresh random direction at every step (projected and
    restored like the others): the random-direction bank control.
    """
    run, t0, sx, hx, steer = b['run'], b['t0'], b['sx'], b['hx'], b['steer']
    output = lambda v: run(v, sx)[0]  # noqa: E731
    oos = torch.cat([b['pool'], b['hold']])
    g = torch.Generator()
    g.set_state(b['gen_state'].clone())
    chain, logs = [t0], []
    for i in range(members):
        start = time.perf_counter()
        with torch.no_grad():
            existing = torch.cat([run(t, steer)[1] for t in chain], dim=1)
        objective = None if name == 'random' else objective_for(name, run, steer, existing)
        t, rec, state = t0.clone(), [], {}
        for s in range(steps):
            t, info = continuation_step(t, output, b['teacher'], None if s == 0 else objective,
                                        step_size=step, tolerance=tolerance, generator=g,
                                        diagnostics=True, curvature=True,
                                        state=state if 'relative_damping' in solver else None,
                                        **solver)
            rec.append({k: info.get(k) for k in (
                'accepted', 'drift', 'step_size', 'cg_relative_residual', 'cg_iterations',
                'restore_iterations', 'backtracks', 'projected_cosine', 'damping', 'top_eigenvalue',
                'gradient_curvature', 'projected_curvature', 'time_curvature', 'wall_time')})
        wall = time.perf_counter() - start - sum(r['time_curvature'] or 0 for r in rec)
        prev = [(run, p) for p in chain]
        with torch.no_grad():
            pred = run(t, hx)[0]
            res = np.array([r['cg_relative_residual'] for r in rec])
            logs.append(dict(
                member=i + 1, wall_time=wall, accepted_steps=int(sum(r['accepted'] for r in rec)),
                mean_cg_relative_residual=float(res.mean()), max_cg_relative_residual=float(res.max()),
                flagged=bool(res.mean() > CONVERGED),
                mean_projected_cosine=float(np.mean([r['projected_cosine'] for r in rec])),
                curvature_ratio=float(np.median([r['projected_curvature'] / r['gradient_curvature']
                                                 for r in rec])),
                restore_iterations=int(sum(r['restore_iterations'] for r in rec)),
                backtracks=int(sum(r['backtracks'] for r in rec)),
                heldout_teacher_mse=float((pred - b['hold_teacher']).square().mean()),
                steering_teacher_mse=float((run(t, sx)[0] - b['teacher']).square().mean()),
                novelty_in_sample=_novelty(run, t, prev, steer),
                novelty_out_of_sample=_novelty(run, t, prev, oos),
                relative_weight_distance=float((t - t0).norm() / t0.norm()),
                steps=rec))
        chain.append(t)
    return chain[1:], logs


def stage2_unit(args):
    table, seed, solvers, out = args
    path = Path(out) / 'stage2' / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    b = build(table, seed)
    prober = Prober(b['task'], seed)
    run = b['run']
    a, r = prober.features(run, b['t0']), prober.x.numpy()
    banks = {'anchor': [a], 'raw': [r], 'raw+anchor': [r, a]}
    for m in (2, 4):
        banks[f'duplicate_{m}'] = [a] * (m + 1)
    member_logs = {}
    for solver_name, key in solvers.items():
        solver = parse_setting(key)
        for name, step in STAGE2_CHAINS:
            chain, logs = run_chain(b, name, step, solver)
            feats = [prober.features(run, t) for t in chain]
            ck = f'{solver_name}/{chain_key(name, step)}'
            member_logs[ck] = logs
            for m in (2, 4):
                banks[f'{ck}_{m}'] = [a] + feats[:m]
    scores = {k: prober.score(v) for k, v in banks.items()}
    # Independent ensemble and wider anchor: deterministic F3 controls on the same splits;
    # reuse F3's stored scores when this run reproduces F3's anchor score exactly.
    f3 = json.loads((F3 / 'stage2' / 'raw' / f'{table}_s{seed}.json').read_text())
    reproduced = all(np.isclose(scores['anchor'][k], f3['scores']['anchor'][k], rtol=0, atol=1e-9)
                     for k in ('full', 'l64'))
    if reproduced:
        for m in (2, 4):
            for c in ('independent', 'wide'):
                scores[f'{c}_{m}'] = f3['scores'][f'{c}_{m}']
    result = dict(table=table, seed=seed, task=b['task']['task'], rows=b['task']['rows'],
                  solvers=solvers, chains=[chain_key(*c) for c in STAGE2_CHAINS],
                  setting=F3_SETTING, f3_anchor_reproduced=bool(reproduced),
                  f3_scores={k: f3['scores'][k] for k in ('residual_2', 'residual_4', 'logdet_2',
                                                         'logdet_4')},
                  parameters=int(b['t0'].numel()), scores=scores, members=member_logs,
                  f3_times=f3['times'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'stage2 {table} s{seed} done', flush=True)
    return str(path)


# ------------------------------------------------------------------ analysis

def interpolate_at(drifts, gains, level):
    """Linear interpolation of gain against log drift; None outside the sampled range."""
    x, y = np.log(np.asarray(drifts)), np.asarray(gains)
    order = np.argsort(x)
    x, y = x[order], y[order]
    lv = math.log(level)
    if lv < x[0] - 1e-12 or lv > x[-1] + 1e-12:
        return None
    return float(np.interp(lv, x, y))


def bank_drift(unit, chain, m):
    return float(np.mean([lg['heldout_teacher_mse'] for lg in unit['members'][chain][:m]]))


def analyze_diagnose(out=OUT):
    units = _load(out, 'diagnose')
    sel = json.loads((Path(out) / 'diagnose' / 'selection.json').read_text())
    by = {}
    for u in units:
        by.setdefault(u['table'], []).append(u)
    spec = []
    for table in PROBLEM + REFERENCE:
        us = by.get(table, [])
        if not us:
            continue
        f = lambda fn: float(np.mean([fn(u) for u in us]))  # noqa: E731
        base = [s['settings']['fixed0.001_cg50_none'] for u in us for s in u['solves']]
        spec.append(dict(
            table=table, seeds=len(us), parameters=us[0]['parameters'], outputs=us[0]['outputs'],
            top=f(lambda u: u['spectrum']['top']),
            top_range=[float(min(u['spectrum']['top'] for u in us)),
                       float(max(u['spectrum']['top'] for u in us))],
            median_ritz=f(lambda u: u['spectrum']['ritz_quantiles'][2]),
            mean_eigenvalue=f(lambda u: u['spectrum']['mean_eigenvalue']),
            top_along_chain=f(lambda u: np.mean([s['top_eigenvalue'] for s in u['solves']])),
            matvec_ms=f(lambda u: u['matvec_time']) * 1e3,
            cg50_residual=float(np.mean([s['relative_residual'] for s in base])),
            cg50_true_residual=float(np.mean([s['true_residual'] for s in base])),
            cg50_peak=float(np.mean([s['max_residual'] for s in base])),
            cg50_peak_iteration=float(np.mean([s['argmax_residual'] for s in base])),
            cg50_at10=float(np.mean([s['residual_at']['10'] for s in base])),
            cg50_at25=float(np.mean([s['residual_at']['25'] for s in base])),
            reference_residual=float(np.mean([s['reference']['relative_residual']
                                              for u in us for s in u['solves']])),
            gradient_curvature=float(np.median([s['gradient_curvature'] for u in us for s in u['solves']])),
            restore_iterations=f(lambda u: np.mean([r['restore_iterations'] for r in u['restoration']])),
            backtracks=f(lambda u: np.mean([r['backtracks'] for r in u['restoration']]))))
    summary = dict(spectrum=spec, selection={k: sel[k] for k in ('threshold', 'cheapest',
                                                                 'cheapest_same_damping')},
                   settings=sel['table'])
    (Path(out) / 'diagnose' / 'summary.json').write_text(json.dumps(summary, indent=1))
    md = ['| table | params | top eigenvalue (range) | median Ritz | mean eigenvalue | κ at damping 1e-3 '
          '| CG 50 residual (true) | peak residual (iteration) | residual at 10 / 25 | ref. CG 600 residual '
          '| matvec ms |', '|' + '---|' * 11]
    for s in spec:
        md.append(f"| {s['table']} | {s['parameters']:,} | {s['top']:.2f} ({s['top_range'][0]:.1f}–"
                  f"{s['top_range'][1]:.1f}) | {s['median_ritz']:.2g} | {s['mean_eigenvalue']:.2g} "
                  f"| {1 + s['top'] / 1e-3:.1e} | {s['cg50_residual']:.2f} ({s['cg50_true_residual']:.2f}) "
                  f"| {s['cg50_peak']:.1f} ({s['cg50_peak_iteration']:.0f}) | {s['cg50_at10']:.1f} / "
                  f"{s['cg50_at25']:.1f} | {s['reference_residual']:.3f} | {s['matvec_ms']:.1f} |")
    md += ['', '| setting | ' + ' | '.join(PROBLEM + REFERENCE) + ' | solve s (problem tables) '
           '| curvature ratio (problem tables) | cos to ref. |', '|' + '---|' * (len(PROBLEM + REFERENCE) + 4)]
    for key, per in sorted(sel['table'].items(), key=lambda kv: np.mean([kv[1][t]['mean_wall']
                                                                         for t in PROBLEM if t in kv[1]])):
        cells = [f"{per[t]['mean_residual']:.2f}" if t in per else '–' for t in PROBLEM + REFERENCE]
        pt = [per[t] for t in PROBLEM if t in per]
        md.append(f"| {key} | " + ' | '.join(cells) +
                  f" | {np.mean([p['mean_wall'] for p in pt]):.2f} "
                  f"| {np.mean([p['curvature_ratio'] for p in pt]):.2g} "
                  f"| {np.mean([p['cosine_reference'] for p in pt]):.2f} |")
    text = '\n'.join(md) + '\n'
    (Path(out) / 'diagnose' / 'tables.md').write_text(text)
    return summary, text


def analyze_stage2(out=OUT, levels=3):
    units = _load(out, 'stage2')
    if not units:
        return None, ''
    by = {}
    for u in units:
        by.setdefault(u['table'], []).append(u)
    solvers = list(units[0]['solvers'])
    rows, fronts, solver_rows = [], [], []
    for table in PROBLEM:
        us = sorted(by.get(table, []), key=lambda u: u['seed'])
        if not us:
            continue
        for sv in solvers:
            logs = [lg for u in us for k, v in u['members'].items() if k.startswith(sv + '/') for lg in v]
            solver_rows.append(dict(
                table=table, solver=sv, setting=us[0]['solvers'][sv],
                mean_residual=float(np.mean([lg['mean_cg_relative_residual'] for lg in logs])),
                flagged=int(sum(lg['flagged'] for lg in logs)), members=len(logs),
                member_wall=float(np.mean([lg['wall_time'] for lg in logs])),
                curvature_ratio=float(np.median([lg['curvature_ratio'] for lg in logs])),
                accepted=int(sum(lg['accepted_steps'] for lg in logs)),
                total_steps=int(sum(len(lg['steps']) for lg in logs)),
                independent_member=float(np.mean([w for u in us for w in u['f3_times']['independent']]))))
        # Nominal comparisons (F3's step 0.1) against every control.
        for sv in solvers:
            for chain in ('residual@0.1', 'logdet@0.1', 'random@0.1'):
                for m in (2, 4):
                    for bud in ('full', 'l64'):
                        s = lambda k: np.array([u['scores'][k][bud] for u in us])  # noqa: E731
                        h = s(f'{sv}/{chain}_{m}')
                        row = dict(table=table, solver=sv, chain=chain, members=m, budget=bud,
                                   hnc=float(h.mean()),
                                   drift=float(np.mean([bank_drift(u, f'{sv}/{chain}', m) for u in us])))
                        for c in ('anchor', 'duplicate', 'independent', 'wide'):
                            k = 'anchor' if c == 'anchor' else f'{c}_{m}'
                            if all(k in u['scores'] for u in us):
                                row[f'minus_{c}'] = ci95(h - s(k))
                        if chain != 'random@0.1':
                            row['minus_random'] = ci95(h - s(f'{sv}/random@0.1_{m}'))
                        rows.append(row)
        # Matched drift: per seed, gain over the anchor interpolated along each solver's front.
        for obj in ('residual', 'logdet', 'random'):
            for m in (2, 4):
                for bud in ('full', 'l64'):
                    pts = {sv: [] for sv in solvers}
                    for u in us:
                        for sv in solvers:
                            chains = [k for k in u['members'] if k.startswith(f'{sv}/{obj}@')]
                            pts[sv].append([(bank_drift(u, k, m), u['scores'][f'{k}_{m}'][bud]
                                             - u['scores']['anchor'][bud]) for k in chains])
                    lo = max(max(min(d for d, _ in p) for p in pts[sv]) for sv in solvers)
                    hi = min(min(max(d for d, _ in p) for p in pts[sv]) for sv in solvers)
                    entry = dict(table=table, objective=obj, members=m, budget=bud,
                                 overlap=[lo, hi] if lo < hi else None, levels=[])
                    if lo < hi:
                        for level in np.exp(np.linspace(math.log(lo), math.log(hi), levels)):
                            vals = {sv: [interpolate_at([d for d, _ in p], [g for _, g in p], level)
                                         for p in pts[sv]] for sv in solvers}
                            lv = dict(drift=float(level))
                            for sv in solvers:
                                lv[sv] = ci95(vals[sv])
                            if len(solvers) == 2:
                                a_, b_ = solvers
                                lv[f'{b_}_minus_{a_}'] = ci95(np.array(vals[b_]) - np.array(vals[a_]))
                            entry['levels'].append(lv)
                    fronts.append(entry)
    summary = dict(solvers={sv: units[0]['solvers'][sv] for sv in solvers}, solver=solver_rows,
                   rows=rows, fronts=fronts,
                   f3_anchor_reproduced=all(u['f3_anchor_reproduced'] for u in units),
                   f3_scores_reproduced=_f3_reproduced(units))
    (Path(out) / 'stage2' / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary, stage2_markdown(summary)


def _f3_reproduced(units):
    """Max abs difference between this run's F3-solver residual/logdet banks and F3's stored scores."""
    diffs = []
    for u in units:
        for obj in ('residual', 'logdet'):
            for m in (2, 4):
                k = f'f3/{obj}@0.1_{m}'
                if k in u['scores']:
                    for bud in ('full', 'l64'):
                        diffs.append(abs(u['scores'][k][bud] - u['f3_scores'][f'{obj}_{m}'][bud]))
    return float(max(diffs)) if diffs else None


def stage2_markdown(summary):
    md = ['### Solver behaviour in the stage 2 chains', '',
          '| table | solver | setting | mean CG residual | members flagged (> 0.3) | accepted steps '
          '| curvature ratio | member s | independent run s |', '|' + '---|' * 9]
    for r in summary['solver']:
        md.append(f"| {r['table']} | {r['solver']} | `{r['setting']}` | {r['mean_residual']:.2f} "
                  f"| {r['flagged']}/{r['members']} | {r['accepted']}/{r['total_steps']} "
                  f"| {r['curvature_ratio']:.2g} | {r['member_wall']:.1f} | {r['independent_member']:.1f} |")
    for bud in ('full', 'l64'):
        md += ['', f'### Step 0.1 (F3 setting), {bud} labels, points', '',
               '| table | solver | bank | m | drift | HNC − anchor | − duplicated | − independent | − wider '
               '| − random bank |', '|' + '---|' * 10]
        for r in summary['rows']:
            if r['budget'] != bud:
                continue
            c = lambda k: fmt(r[k]) if k in r else '–'  # noqa: E731
            md.append(f"| {r['table']} | {r['solver']} | {r['chain']} | {r['members']} | {r['drift']:.1e} "
                      f"| {c('minus_anchor')} | {c('minus_duplicate')} | {c('minus_independent')} "
                      f"| {c('minus_wide')} | {c('minus_random')} |")
    md += ['', '### Matched drift: gain over the anchor interpolated along each solver\'s step-size front', '',
           '| table | objective | m | labels | held-out drift | ' + ' | '.join(summary['solvers'])
           + ' | difference |', '|' + '---|' * (6 + len(summary['solvers']))]
    for f in summary['fronts']:
        if not f['levels']:
            md.append(f"| {f['table']} | {f['objective']} | {f['members']} | {f['budget']} | no overlap | "
                      + ' | '.join('–' for _ in summary['solvers']) + ' | – |')
        for lv in f['levels']:
            diff = next((fmt(v) for k, v in lv.items() if k.endswith('_minus_' + list(summary['solvers'])[0])), '–')
            md.append(f"| {f['table']} | {f['objective']} | {f['members']} | {f['budget']} | {lv['drift']:.1e} | "
                      + ' | '.join(fmt(lv[s]) for s in summary['solvers']) + f' | {diff} |')
    text = '\n'.join(md) + '\n'
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['diagnose', 'select', 'stage2', 'analyze'])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--tables', nargs='*')
    p.add_argument('--seeds', nargs='*', type=int, default=list(SEEDS))
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--solver', help='stage 2 converged setting key (default: selection.json)')
    args = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    out = Path(args.out)
    if args.stage == 'diagnose':
        tables = args.tables or list(PROBLEM + REFERENCE)
        jobs = [(t, s, str(out)) for s in args.seeds for t in tables]
        _map(diagnose_unit, jobs, args.workers)
    elif args.stage == 'select':
        res = select(out)
        print(json.dumps({k: res[k] for k in ('cheapest', 'cheapest_same_damping')}, indent=1))
    elif args.stage == 'stage2':
        sel = json.loads((out / 'diagnose' / 'selection.json').read_text())
        solvers = {'f3': 'fixed0.001_cg50_none',
                   'converged': args.solver or sel['cheapest_same_damping'] or sel['cheapest']}
        tables = args.tables or list(PROBLEM)
        jobs = [(t, s, solvers, str(out)) for s in args.seeds for t in tables]
        _map(stage2_unit, jobs, args.workers)
    else:
        if (out / 'diagnose' / 'raw').exists():
            print(analyze_diagnose(out)[1])
        if (out / 'stage2' / 'raw').exists():
            print(analyze_stage2(out)[1])
            (out / 'stage2' / 'tables.md').write_text(analyze_stage2(out)[1])


def _map(fn, jobs, workers):
    if workers > 1:
        with Pool(workers) as pool:
            for r in pool.imap_unordered(fn, jobs):
                print(r, flush=True)
    else:
        for j in jobs:
            print(fn(j), flush=True)


if __name__ == '__main__':
    main()
