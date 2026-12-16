"""Round 4 direction 2, real-table check of the reconstruction objectives.

Promotes the objectives that beat random walks in K2's latent-factor world
(``labelfree_objectives``) to K3's wide VICReg anchor (4 residual blocks of
width 256, 32-dimensional projector preserved; the narrow-output regime) on
K3's stage 2 tables. One member per objective, steered on the last tap with
K3's stage 2 solver settings (damping 1e-2, CG 30, drift-only acceptance,
tolerance 2 % of the output variance, 20 steps). Initial step sizes are in
``STEP``: 10 for the random walk and 0.2 for residual steering as in K3, 2.0
for the reconstruction objectives; backtracking against the tolerance cuts each.

Controls on the last tap: anchor, an independently pretrained anchor, raw
columns, raw + anchor and all anchor taps concatenated (free baselines), and a
random-walk member. Probes: ``strong_anchor.Prober`` (10 paired resplits, full
and 64 labels).

    python -m hnc_repr.experiments.labelfree_tables run --workers 4
    python -m hnc_repr.experiments.labelfree_tables analyze
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .. import labelfree
from ..latent_factors import affine_r2
from ..objectives import residual_novelty
from ..ssl_anchors import SSLConfig, preserved_rows, pretrain_ssl
from ..tabular import functional_model
from .ssl_anchors import STAGE2, load_or_pretrain, pretrain_config, walk_member
from .strong_anchor import Prober, ci95, load_task

OUT = Path('results/r4_labelfree_objectives/tables')
MODELS = Path('runs/r4lf_tables/models')
TABLES = ('synthetic', 'adult', 'california-housing')
SEEDS = (0, 1, 2)
LR = 1e-3                       # K3's label-free recipe selection for VICReg
WALKS = ('random', 'residual', 'recon_raw', 'recon_resid')
CFG = dict(STAGE2, steps=20)
# Initial step size per walk (backtracking against the drift tolerance cuts it). K3 used 0.2 for
# steered walks and 10 for random ones. A scout at 0.2 left reconstruction walks at a fifth to a
# tenth of the random walk's held-out drift, so they start at 2.0 to compare at similar drift.
STEP = {'random': CFG['random_step_size'], 'residual': CFG['step_size'], 'recon_raw': 2.0,
        'recon_resid': 2.0}


def make_objective(name, run, steer, last, anchor_last):
    rep = lambda t: run(t, steer)[1][:, last]  # noqa: E731
    if name == 'random':
        return None
    if name == 'residual':
        return lambda t: residual_novelty(rep(t), anchor_last)
    x = labelfree._standardise(steer)
    if name == 'recon_raw':
        t = x
    elif name == 'recon_resid':
        # Stronger ridge than in the synthetic world: 256 predictors on 512 steering rows.
        t = labelfree.residualise(x, anchor_last, ridge=1e-1)
    else:
        raise ValueError(name)
    return lambda th: labelfree.readout_score(rep(th), t)


def unit(args):
    table, seed, out = args
    path = Path(out) / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:CFG['steering_size']], x[parts[2]]
    prober = Prober(task, seed)
    start = time.perf_counter()
    anchor, _ = load_or_pretrain(pool, 'vicreg', LR, seed, table, models=MODELS)
    anchor_seconds = time.perf_counter() - start
    ssl, width = anchor.cfg, anchor.cfg.width
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(anchor.state_dict(), MODELS / f'{table}_s{seed}_vicreg_lr{LR:g}.pt')
    gen = torch.Generator().manual_seed(seed + 42)
    sx, hx = preserved_rows(steer, pool, ssl, gen), preserved_rows(hold, pool, ssl, gen)
    gen_state = gen.get_state()
    t0, run = functional_model(anchor)
    last = slice((ssl.blocks - 1) * width, ssl.blocks * width)
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
        out_var = float(hold_teacher.var(0).mean())
        anchor_last = run(t0, steer)[1][:, last]
        hold0 = run(t0, hold)[1][:, last]
    tolerance = CFG['tolerance_rel'] * out_var
    feats = lambda t: prober.features(run, t)[:, last]  # noqa: E731
    anchor_f = feats(t0)
    with torch.no_grad():
        anchor_all = prober.features(run, t0)
    raw = prober.x.numpy()
    sets = {'anchor': [anchor_f], 'raw': [raw], 'raw+anchor': [raw, anchor_f],
            'anchor_all_taps': [anchor_all]}
    walks = {}
    for name in WALKS:
        g = torch.Generator()
        g.set_state(gen_state.clone())
        objective = make_objective(name, run, steer, last, anchor_last)
        start = time.perf_counter()
        t, steps = walk_member(run, t0, sx, teacher, objective, g, CFG, tolerance, STEP[name])
        wall = time.perf_counter() - start
        with torch.no_grad():
            pred = run(t, hx)[0]
            zh = run(t, hold)[1][:, last]
        f = feats(t)
        sets[name] = [f]
        sets[f'anchor+{name}'] = [anchor_f, f]
        walks[name] = dict(
            wall_seconds=wall, accepted=int(sum(bool(s['accepted']) for s in steps)),
            mean_step_size=float(np.mean([s['step_size'] for s in steps])),
            mean_cg_relative_residual=float(np.mean([s['cg_relative_residual'] for s in steps])),
            heldout_teacher_mse_rel=float((pred - hold_teacher).square().mean()) / out_var,
            affine_r2_last=affine_r2(zh, hold0),
            novelty_vs_anchor=float(residual_novelty(zh, hold0)),
            objective_first_last=None if objective is None else
            [float(objective(t0).detach()), float(objective(t).detach())])
        print(f'{table} s{seed} {name} drift/var={walks[name]["heldout_teacher_mse_rel"]:.4f} '
              f'R2={walks[name]["affine_r2_last"]:.3f} {wall:.0f}s', flush=True)
    start = time.perf_counter()
    ind, _ = pretrain_ssl(pool, SSLConfig(objective='vicreg', width=width),
                          pretrain_config(seed + 100, LR))
    ind_seconds = time.perf_counter() - start
    with torch.no_grad():
        ind_f = ind(prober.x)[1][:, last].numpy()
    sets['independent'] = [ind_f]
    sets['anchor+independent'] = [anchor_f, ind_f]
    scores = {name: prober.score(blocks) for name, blocks in sets.items()}
    result = dict(table=table, seed=seed, task=task['task'], cfg=CFG, tolerance=tolerance,
                  output_variance=out_var, anchor_seconds=anchor_seconds,
                  independent_seconds=ind_seconds, walks=walks, scores=scores)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f'{table} s{seed} done', flush=True)
    return str(path)


def analyze(out=OUT):
    out = Path(out)
    rows = [json.loads(p.read_text()) for p in sorted((out / 'raw').glob('*.json'))]
    by_table = {}
    for r in rows:
        by_table.setdefault(r['table'], []).append(r)
    comps = [('recon_raw', 'anchor'), ('recon_resid', 'anchor'), ('recon_raw', 'random'),
             ('recon_resid', 'random'), ('recon_resid', 'independent'), ('residual', 'random'),
             ('anchor+recon_raw', 'anchor+random'), ('anchor+recon_resid', 'anchor+random'),
             ('anchor+recon_resid', 'anchor+independent'), ('anchor+recon_resid', 'raw+anchor'),
             ('anchor+recon_raw', 'raw+anchor'), ('anchor+recon_resid', 'anchor_all_taps'),
             ('raw+anchor', 'anchor'), ('anchor+independent', 'anchor')]
    lines = ['# Real-table check: tables (generated by `labelfree_tables analyze`)', '',
             'Last-tap probe scores (tuned logistic accuracy or clipped tuned-ridge R²), mean of '
             '10 resplits per seed; differences paired by seed, mean ± 95 % t half-width over '
             f'{len(SEEDS)} seeds, in points.', '']
    summary = {}
    for table, rs in by_table.items():
        metrics = list(rs[0]['scores']['anchor'])
        sets = list(rs[0]['scores'])
        lines += [f'## {table} ({rs[0]["task"]}, {len(rs)} seeds)', '',
                  '| set | ' + ' | '.join(metrics) + ' |', '|---|' + '---|' * len(metrics)]
        for s in sets:
            lines.append(f'| {s} | ' + ' | '.join(
                f'{np.mean([r["scores"][s][m] for r in rs]):.3f}' for m in metrics) + ' |')
        lines += ['', '| comparison | ' + ' | '.join(metrics) + ' |', '|---|' + '---|' * len(metrics)]
        summary[table] = {}
        for a, b in comps:
            cells = []
            for m in metrics:
                vals = [r['scores'][a][m] - r['scores'][b][m] for r in rs]
                mean, half = ci95(vals)
                summary[table][f'{a} - {b} / {m}'] = {'mean': mean, 'half_width': half,
                                                      'per_seed': vals}
                cells.append(f'{100 * mean:+.1f} ± {100 * half:.1f}')
            lines.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
        lines += ['', '| walk | held-out drift / output var | affine R² last tap | novelty vs anchor | '
                  'accepted steps | mean step | wall s |', '|---|---|---|---|---|---|---|']
        for w in WALKS:
            g = lambda k, w=w: np.mean([r['walks'][w][k] for r in rs])  # noqa: E731
            lines.append(f'| {w} | {g("heldout_teacher_mse_rel"):.4f} | {g("affine_r2_last"):.3f} | '
                         f'{g("novelty_vs_anchor"):.3f} | {g("accepted"):.1f} | '
                         f'{g("mean_step_size"):.3f} | {g("wall_seconds"):.0f} |')
        lines += ['', f'Anchor pretraining {np.mean([r["anchor_seconds"] for r in rs]):.0f} s '
                  f'(0 when loaded), independent anchor {np.mean([r["independent_seconds"] for r in rs]):.0f} s.', '']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, default=float))
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=('run', 'analyze'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tables', nargs='*', default=list(TABLES))
    ap.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.task == 'run':
        jobs = [(t, s, a.out) for t in a.tables for s in a.seeds]
        if a.workers <= 1:
            for j in jobs:
                unit(j)
        else:
            with Pool(a.workers) as p:
                for r in p.imap_unordered(unit, jobs):
                    print(r, flush=True)
    else:
        analyze(a.out)


if __name__ == '__main__':
    main()
