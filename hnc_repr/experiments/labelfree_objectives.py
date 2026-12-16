"""Round 4, direction 2: screen label-free steering objectives in K2's latent-factor world.

The world, anchors and solver are K2's (``hnc_repr.latent_factors``,
``hnc_repr.experiments.latent_factors``): supervised TapNet anchor A preserving
4 source logits (factor s1) on 1,024 steering rows, a 64-dimensional final
representation that discards most of s2, s3 and s2*s3. A label-free objective
"works" if steering towards it recovers those factors better than a random
projected walk of the same number of equal-length steps (matched nominal
drift; realised held-out drift is reported) and better than an independently
trained anchor.

Stages (weights under ``--runs``, default ``runs/r4lf``; never in ``results/``)::

    python -m hnc_repr.experiments.labelfree_objectives anchors --workers 4
    python -m hnc_repr.experiments.labelfree_objectives walks --stage 1 --workers 4
    python -m hnc_repr.experiments.labelfree_objectives probe --stage 1 --workers 4
    python -m hnc_repr.experiments.labelfree_objectives analyze

Stage 1 screens single members (random has 3 members, which stage 2 reuses
as the bank control). Stage 2 runs 3-member banks for the objectives named in
``BANKS``.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .. import labelfree
from sklearn.linear_model import RidgeCV

from ..evaluation import BlockTransform
from ..core import continuation_step
from ..latent_factors import TASKS, compare, flat, head_spectrum, preserved_inputs, targets
from ..tabular import corrupt
from .h2_pareto import probe_splits as stratified_splits
from .latent_factors import ANCHOR_STEPS, SOLVER, Seed, anchor_jobs, anchor_unit
from .strong_anchor import ALPHAS, regression_splits, tuned_ridge

RUNS = Path('runs/r4lf')
OUT = Path('results/r4_labelfree_objectives')
SEEDS = (0, 1, 2, 3, 4)
INDEPENDENT = 3
STEPS = 50
CHECKPOINTS = (10, 25, 50)
# Stage 1: name -> (spec, members). Random has 3 members so stage 2 can reuse it as the bank control.
SCREEN = {
    'random': ('random', 3),
    'residual': ('residual', 1),
    'xnov': ('xnov', 1),
    'knov': ('knov', 1),
    'recon_raw': ('recon_raw', 1),
    'recon_resid': ('recon_resid', 1),
    'recon_tap0': ('recon_tap0', 1),
    'infomax': ('infomax', 1),
    'ica': ('ica', 1),
    'oracle': ('oracle', 1),
}
# Stage 2 banks, chosen from the stage 1 screen (see REPORT.md): the three reconstruction
# objectives beat random walks clearly, infomax weakly. recon_raw has no diversity term
# (every member gets the same targets), so it tests whether residualising matters for banks.
BANKS = {
    'recon_resid_bank': ('recon_resid', 3),
    'recon_tap0_bank': ('recon_tap0', 3),
    'recon_raw_bank': ('recon_raw', 3),
    'infomax_bank': ('infomax', 3),
}
PROBE_TASKS = ('s2', 's3', 's4', 's2s3', 's1')
BUDGETS = (16, 64, None)
REPEATS = 5


def walks_for(stage):
    return SCREEN if stage == 1 else BANKS


def budget_name(b):
    return 'full' if b is None else f'l{b}'


def context(s, run, theta0, previous, spec):
    """Fixed tensors that the objectives need, on the steering rows."""
    with torch.no_grad():
        taps = run(theta0, s.steer, return_taps=True)[2]
    gen = torch.Generator().manual_seed(40_000 + s.seed)
    x_aug, _ = corrupt(s.steer, s.pre, 0.3, gen)
    ctx = {'x': s.steer, 'x_aug': x_aug, 'existing': torch.cat(previous, dim=1),
           'anchor_tap0': taps[0], 'anchor_width': previous[0].shape[1], 'seed': s.seed}
    if spec == 'oracle':
        steer = s.splits['steer']
        ctx['oracle_targets'] = torch.cat([targets(s.world['tasks'][k][steer], TASKS[k])
                                           for k in ('s2', 's3', 's4')], dim=1)
    return ctx


def walk(theta, output, target, objective, *, steps, checkpoints, generator, **solver):
    """K2's walk loop, but a step whose solve fails (non-finite CG curvature) ends the walk.

    Later checkpoints then hold the last good theta and ``stopped_at`` records
    the failing step (``None`` if the walk finished).
    """
    saved, log, stopped = {}, [], None
    for step in range(1, steps + 1):
        try:
            theta, info = continuation_step(theta, output, target, objective,
                                            generator=generator, diagnostics=True, **solver)
        except FloatingPointError:
            stopped = step
            break
        log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                    'cg_relative_residual', 'cg_iterations', 'backtracks', 'wall_time',
                    'objective', 'objective_decreased', 'damping')})
        if step in checkpoints:
            saved[step] = theta.clone()
    for step in checkpoints:
        saved.setdefault(step, theta.clone())
    return theta, saved, log, stopped


def walk_unit(args):
    seed, name, stage, runs = args
    torch.set_num_threads(1)
    spec, members = walks_for(stage)[name]
    s = Seed(seed, 'supervised')
    d = s.dir(runs) / 'walks'
    d.mkdir(parents=True, exist_ok=True)
    done = d / f'{name}.json'
    if done.exists():
        return json.loads(done.read_text())['summary']
    model = s.load(runs, 'A', 'supervised')
    theta0, run = flat(model)
    inputs = preserved_inputs(model, s.steer, s.pre, seed)
    output = lambda t: run(t, inputs)[0]
    target = output(theta0).detach()
    previous = [run(theta0, s.steer)[1].detach()]
    logs = []
    for m in range(members):
        gen = torch.Generator().manual_seed(8_000 + 100 * seed + 10 * m + sum(map(ord, name)) % 97)
        objective = labelfree.make_objective(spec, run, context(s, run, theta0, previous, spec))
        start = time.perf_counter()
        theta, saved, log, stopped = walk(theta0, output, target, objective, steps=STEPS,
                                 checkpoints=CHECKPOINTS, generator=gen, accept='drift',
                                 state={'generator': torch.Generator().manual_seed(seed + m)},
                                 **SOLVER)
        wall = time.perf_counter() - start
        for step, th in saved.items():
            torch.save(th, d / f'{name}_m{m}_s{step}.pt')
        previous.append(run(theta, s.steer)[1].detach())
        objective_trace = [r['objective'] for r in log]
        logs.append({'member': m, 'wall_seconds': wall, 'log': log, 'stopped_at': stopped})
        print(json.dumps({'seed': seed, 'name': name, 'member': m, 'wall': round(wall),
                          'objective_first': objective_trace[0] if log else None,
                          'objective_last': objective_trace[-1] if log else None,
                          'stopped_at': stopped}), flush=True)
    summary = {'seed': seed, 'name': name, 'spec': spec, 'members': members, 'stage': stage,
               'wall_seconds': [l['wall_seconds'] for l in logs],
               'accepted_fraction': [float(np.mean([r['accepted'] for r in l['log']])) for l in logs],
               'mean_cg_residual': [float(np.mean([r['cg_relative_residual'] for r in l['log']]))
                                    for l in logs],
               'objective_trace': [[r['objective'] for r in l['log']] for l in logs],
               'stopped_at': [l['stopped_at'] for l in logs]}
    done.write_text(json.dumps({'summary': summary, 'logs': logs}, default=float))
    return summary


def ridge_classifier(train_blocks, test_blocks, y_train, y_test, alphas=ALPHAS):
    """Accuracy of a one-hot ridge classifier with ``tuned_ridge``'s scaling and LOO alpha.

    Used for s4 instead of K2's tuned logistic probe, which costs about 60 s per
    64-dimensional feature set here (over 5 hours for the screen).
    """
    tf = BlockTransform().fit(train_blocks)
    xtr, xte = tf.transform(train_blocks), tf.transform(test_blocks)
    xte = np.clip(xte, xtr.min(axis=0), xtr.max(axis=0))
    classes = np.unique(y_train)
    onehot = (y_train[:, None] == classes[None, :]).astype(float)
    model = RidgeCV(alphas=alphas).fit(xtr, onehot - onehot.mean(0))
    return float((classes[model.predict(xte).argmax(1)] == y_test).mean())


class Prober:
    """Paired probe splits on the probe pool (nested budgets), as in K2 with fewer repeats."""

    def __init__(self, s):
        self.s = s
        self.y = {k: s.world['tasks'][k][s.splits['pool']] for k in PROBE_TASKS}
        self.splits = {}
        for k in PROBE_TASKS:
            make = stratified_splits if TASKS[k] == 'clf' else (
                lambda y, seed, r, b: regression_splits(len(y), seed, r, b))
            self.splits[k] = {b: make(self.y[k], s.seed, REPEATS, b or 0) for b in BUDGETS}

    def score(self, blocks, tasks=PROBE_TASKS):
        out = {}
        for k in tasks:
            y = self.y[k]
            for b in BUDGETS:
                vals = []
                for split in self.splits[k][b]:
                    tr, te = (split[0] if b is None else split[2]), split[1]
                    a, c = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
                    if TASKS[k] == 'clf':
                        vals.append(ridge_classifier(a, c, y[tr], y[te]))
                    else:
                        vals.append(tuned_ridge(a, c, y[tr], y[te], clip=True)['r2'])
                out[f'{k}/{budget_name(b)}'] = float(np.mean(vals))
        return out


PROBE_PARTS = 4


def probe_unit(args):
    """Probe one share of the feature sets of one seed for one stage; resumable per set.

    Part 0 also computes the walk diagnostics. :func:`merge_parts` joins the parts.
    """
    seed, stage, runs, part = args
    torch.set_num_threads(1)
    import warnings
    warnings.filterwarnings('ignore')
    s = Seed(seed, 'supervised')
    if (s.dir(runs) / f'probe_stage{stage}.json').exists():
        return {'seed': seed, 'stage': stage, 'cached': True}
    path = s.dir(runs) / f'probe_stage{stage}_p{part}.json'
    if path.exists():
        return {'seed': seed, 'stage': stage, 'part': part, 'cached': True}
    anchor = s.load(runs, 'A', 'supervised')
    theta0, run = flat(anchor)
    feats = lambda th: run(th, s.pool)[1].detach().numpy()
    with torch.no_grad():
        anchor_f = anchor(s.pool)[1].numpy()
    sets, diag = {}, {}
    if stage == 1:
        sets['anchor'] = [anchor_f]
        sets['raw'] = [s.pool.numpy()]
        with torch.no_grad():
            sets['anchor_tap0'] = [anchor(s.pool, return_taps=True)[2][0].numpy()]
        ind_f = []
        for j in range(INDEPENDENT):
            m = s.load(runs, f'A_ind{j}', 'supervised')
            with torch.no_grad():
                ind_f.append(m(s.pool)[1].numpy())
            if part == 0:
                diag[f'independent/A_ind{j}'] = compare(flat(m)[1], flat(m)[0], theta0, s.hold,
                                                        ref_run=run)
        sets['independent_alone'] = [ind_f[0]]
        sets['anchor+independent1'] = [anchor_f, ind_f[0]]
        sets['anchor+independent3'] = [anchor_f] + ind_f
    else:
        # Free baselines a practitioner already has: raw columns and the anchor's first layer.
        with torch.no_grad():
            tap0 = anchor(s.pool, return_taps=True)[2][0].numpy()
        sets['anchor+raw'] = [anchor_f, s.pool.numpy()]
        sets['anchor+tap0'] = [anchor_f, tap0]
    for name, (spec, members) in walks_for(stage).items():
        member_f = []
        for m in range(members):
            for step in CHECKPOINTS:
                th = torch.load(s.dir(runs) / 'walks' / f'{name}_m{m}_s{step}.pt')
                if part == 0:
                    rep = compare(run, th, theta0, s.hold)
                    rep['head_singular_values'] = head_spectrum(run, th).tolist()
                    with torch.no_grad():
                        out = run(th, s.hold)[0].argmax(1).numpy()
                        ref = run(theta0, s.hold)[0].argmax(1).numpy()
                    rep['source_agreement'] = float((out == ref).mean())
                    diag[f'{name}/m{m}/s{step}'] = rep
                if m == 0:
                    sets[f'{name}@{step}'] = [feats(th)]
                if step == STEPS:
                    member_f.append(feats(th))
        sets[f'anchor+{name}1'] = [anchor_f, member_f[0]]
        if members > 1:
            sets[f'anchor+{name}{members}'] = [anchor_f] + member_f
    partial = s.dir(runs) / f'probe_stage{stage}_p{part}.partial.json'
    scores = json.loads(partial.read_text())['scores'] if partial.exists() else {}
    prober = Prober(s)
    for i, (name, blocks) in enumerate(sets.items()):
        if i % PROBE_PARTS == part and name not in scores:
            scores[name] = prober.score(blocks)
            partial.write_text(json.dumps({'scores': scores}))
    path.write_text(json.dumps({'seed': seed, 'stage': stage, 'scores': scores,
                                'diagnostics': diag}))
    partial.unlink(missing_ok=True)
    return {'seed': seed, 'stage': stage, 'part': part, 'sets': len(scores)}


def merge_parts(runs, seed, stage):
    """Join ``probe_stage<k>_p*.json`` into ``probe_stage<k>.json`` once all parts exist."""
    d = Path(runs) / f'seed{seed}'
    parts = [d / f'probe_stage{stage}_p{p}.json' for p in range(PROBE_PARTS)]
    if not all(p.exists() for p in parts):
        return False
    merged = {'seed': seed, 'stage': stage, 'scores': {}, 'diagnostics': {}}
    for p in parts:
        r = json.loads(p.read_text())
        merged['scores'].update(r['scores'])
        merged['diagnostics'].update(r['diagnostics'])
    (d / f'probe_stage{stage}.json').write_text(json.dumps(merged))
    for p in parts:
        p.unlink()
    return True


def _run(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers) as pool:
        return list(pool.imap_unordered(fn, jobs))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=('anchors', 'walks', 'probe', 'analyze'))
    ap.add_argument('--stage', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--runs', default=str(RUNS))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.task == 'anchors':
        keep = {'A'} | {f'A_ind{j}' for j in range(INDEPENDENT)}
        jobs = [j for j in anchor_jobs(a.runs, a.seeds) if j[1] in keep]
        for info in _run(anchor_unit, jobs, a.workers):
            print(json.dumps(info), flush=True)
    elif a.task == 'walks':
        names = [n for n in walks_for(a.stage) if a.only is None or n in a.only]
        jobs = [(s, n, a.stage, a.runs) for n in names for s in a.seeds]
        jobs.sort(key=lambda j: -walks_for(a.stage)[j[1]][1])
        for info in _run(walk_unit, jobs, a.workers):
            print(json.dumps({k: info[k] for k in ('seed', 'name', 'wall_seconds')}), flush=True)
    elif a.task == 'probe':
        jobs = [(s, a.stage, a.runs, p) for s in a.seeds for p in range(PROBE_PARTS)]
        for info in _run(probe_unit, jobs, a.workers):
            print(json.dumps(info), flush=True)
        for s in a.seeds:
            merge_parts(a.runs, s, a.stage)
    else:
        from .labelfree_report import analyze
        analyze(a.runs, a.out, a.seeds)


if __name__ == '__main__':
    main()
