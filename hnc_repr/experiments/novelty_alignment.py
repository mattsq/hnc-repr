"""Novelty orientation: does a member's anchor-residual kernel align with downstream tasks?

Earlier rounds measured how *much* novelty HNC walks create. This driver
measures where it *points*: the centred kernel-target alignment
(``hnc_repr.alignment``) between each member's anchor-residual features and
several downstream targets, on held-out rows, permutation-adjusted, across
walk checkpoints, steering objectives and tasks. It tests the prediction that
early continuation moves amplify task-aligned directions while long walks put
capacity into task-irrelevant ones, which would explain K4's step-25 probe
peak.

Two arms:

* ``tables``: K4's setups (``small-synthetic``, ``strong-synthetic``,
  ``strong-adult``), K4 anchors and solver (drift acceptance, fixed damping
  1e-2, CG 50, step 0.1, tolerance 1e-3). Walks: residual novelty (K4),
  label readout steering on the 256 steering rows (labelled positive
  control), and a random projected walk at a larger step (drift-matched
  control). Tasks: the table label plus derived targets, some label-relevant
  and some not (``table_tasks``).
* ``k2``: K2's latent-factor world, supervised anchor A preserving 4 source
  logits, K2 solver. Walks: random, residual, reconstruction of raw columns
  residualised on the anchor (``recon_resid``, round 4), readout steering on
  s2 (K2) and the s2/s3/s4 oracle readout (round 4). Tasks s1 to s4 and s2*s3;
  s2, s3 and s2*s3 are largely discarded by the anchor.

Independently trained anchors are scored as members too (reference).

Usage::

    python -m hnc_repr.experiments.novelty_alignment anchors --workers 4
    python -m hnc_repr.experiments.novelty_alignment walks --workers 4
    python -m hnc_repr.experiments.novelty_alignment measure --workers 4
    python -m hnc_repr.experiments.novelty_alignment analyze

Member features at each checkpoint are kept under ``runs/novelty_alignment``
(git-ignored); per-unit measurements go to ``results/novelty_alignment/raw``.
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

from .. import alignment
from ..latent_factors import TASKS as K2_TASKS, flat, preserved_inputs, readout_score, targets
from ..walks import Diagnostics, WalkConfig, run_walk, split_functional

RUNS = Path('runs/novelty_alignment')
OUT = Path('results/novelty_alignment')
SEEDS = (0, 1, 2)
TABLE_SETUPS = ('small-synthetic', 'strong-synthetic', 'strong-adult')
TABLE_STEPS = {'small': 500, 'strong': 250}
TABLE_CHECKPOINTS = (5, 10, 25, 50, 100, 175, 250, 500)
# K4 solver (fixed damping 1e-2, CG 50, drift acceptance). The random walk uses a
# larger step so its held-out drift is comparable to the steered walks' (K4: at
# step 0.1 random walks barely move).
TABLE_WALKS = {
    'residual': dict(objective='residual', step_size=0.1),
    'label': dict(objective='label', step_size=0.1),
    'random': dict(objective='random', step_size=1.0),
}
TABLE_INDEPENDENT = (1, 2)          # K4 anchor cache indices of independent anchors
K2_STEPS = 100
K2_CHECKPOINTS = (2, 5, 10, 25, 50, 100)
K2_WALKS = {
    'random': 'random',
    'residual': 'residual',
    'recon_resid': 'recon_resid',
    'readout_s2': 'readout:s2',
    'oracle': 'oracle',
}
K2_INDEPENDENT = ('A_ind0', 'A_ind1')
K2_PROBE_TASKS = ('s1', 's2', 's3', 's4', 's2s3')
PROBE_REPEATS = 5
PROBE_BUDGET = 64
PERMUTATIONS = 200
ALIGN_SPLITS = 3


# ------------------------------------------------------------------ tasks

def _adult_fnlwgt():
    """adult's excluded ``fnlwgt`` column, aligned with ``load_table('adult')`` rows."""
    from ..datasets import _raw_table, decode_indices, fetch, load_manifest
    m = load_manifest('adult')
    data = fetch(m['source'], m['sha256'])
    m2 = dict(m, excluded_columns=[])
    numeric, _, y, names = _raw_table('adult', m2, data)
    keep = np.array([v is not None for v in y]) if y.dtype == object else np.ones(len(y), bool)
    rows = np.flatnonzero(keep)
    if m.get('subsample'):
        rows = decode_indices(m['subsample']['row_ids'])
    return numeric[rows, names.index('fnlwgt')]


def table_tasks(table, seed, idx):
    """Downstream targets on rows ``idx``: name -> (values, 'clf' | 'reg', note)."""
    if table == 'synthetic':
        from ..tabular import load_data
        raw, y = load_data('synthetic', None, None, seed)
        x = raw[idx]
        return {
            'label': (np.asarray(y)[idx], 'clf', 'the table label'),
            'x0x1': (x[:, 0] * x[:, 1], 'reg', 'label component (interaction)'),
            'sin_x2': (np.sin(x[:, 2]), 'reg', 'label component (nonlinear)'),
            'x3': (x[:, 3], 'reg', 'label component (linear input)'),
            'x4x5': (x[:, 4] * x[:, 5], 'reg', 'label-irrelevant interaction'),
            'x4sq': (x[:, 4] ** 2, 'reg', 'label-irrelevant nonlinear'),
        }
    if table == 'adult':
        from ..datasets import load_table
        t = load_table('adult')
        num = list(t.numeric_columns)
        cat = list(t.categorical_columns)
        sex = np.array([v == 'Male' for v in t.categorical[idx, cat.index('sex')]], dtype=int)
        married = np.array([str(v).startswith('Married') for v in
                            t.categorical[idx, cat.index('marital_status')]], dtype=int)
        return {
            'label': (np.asarray(t.y)[idx], 'clf', 'the table label (income > 50k)'),
            'sex': (sex, 'clf', 'input column'),
            'married': (married, 'clf', 'derived from an input column'),
            'age': (t.numeric[idx, num.index('age')], 'reg', 'input column'),
            'log_fnlwgt': (np.log(_adult_fnlwgt()[idx]), 'reg', 'column excluded from the inputs'),
        }
    raise ValueError(table)


# ------------------------------------------------------------------ table arm

def table_unit(args):
    """One (setup, seed, walk) of the tables arm; saves features at checkpoints."""
    setup, seed, walk, runs = args
    from .long_walks import SETUPS, load_anchor, setup_data
    from .strong_anchor import Prober
    out = Path(runs) / 'tables' / f'{setup}_s{seed}_{walk}'
    if (out.with_suffix('.json')).exists():
        return str(out)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    d = setup_data(setup, seed)
    kind = SETUPS[setup][1]
    model, _ = load_anchor(setup, seed, 0, d['pool'].shape[1])
    theta0, encode, _ = split_functional(model)
    diag = Diagnostics(model, theta0, d['hold'], d['hold_corrupt'], d['hold_mask'])
    prober = Prober(d['task'], seed, repeats=PROBE_REPEATS)
    spec = TABLE_WALKS[walk]
    steps = TABLE_STEPS[kind]
    cfg = WalkConfig(steps=steps, objective='random' if spec['objective'] == 'label' else
                     spec['objective'], step_size=spec['step_size'], accept='drift',
                     damping=1e-2, cg_steps=50, seed=seed,
                     checkpoints=tuple(c for c in TABLE_CHECKPOINTS if c <= steps),
                     probe_at=tuple(c for c in TABLE_CHECKPOINTS if c <= steps),
                     saturation_after=10 ** 9)
    feats = {}

    def probe(theta):
        with torch.no_grad():
            feats[len(feats)] = encode(theta, prober.x).numpy().astype(np.float32)
        return {}

    if spec['objective'] == 'label':
        # Labelled positive control: cross-fitted ridge readout of the table label on
        # the steering rows (latent_factors.readout_score), steered with K4's solver.
        steer_y = d['task']['y'][d['task']['parts'][1]][: len(d['steer'])]
        t = targets(steer_y, 'clf' if d['task']['task'] == 'classification' else 'reg')
        res = run_walk(model, d['steer'], d['steer_inputs'], diag, cfg, probe=probe,
                       objective=lambda th: readout_score(encode(th, d['steer']), t))
        res['label'] = 'label_drift_fix0.01'
    else:
        res = run_walk(model, d['steer'], d['steer_inputs'], diag, cfg, probe=probe)
    steps_saved = [r['step'] for r in res['records'] if 'probe' in r]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), steps=np.array(steps_saved),
                        **{f'f{i}': feats[i] for i in range(len(feats))})
    for r in res['records']:
        r.pop('probe', None)
        r.pop('decoder', None)
    res.update(setup=setup, seed=seed, walk=walk)
    out.with_suffix('.json').write_text(json.dumps(res, default=float))
    last = res['records'][-1]
    print(f'[tables] {setup} s{seed} {walk}: step {last["step"]} mse '
          f'{last["heldout_teacher_mse"]:.1e} r2 {last["affine_r2"]:.2f} t {last["wall_time"]:.0f}s',
          flush=True)
    return str(out)


# ------------------------------------------------------------------ K2 arm

def k2_anchor_jobs(runs, seeds):
    from ..latent_factors import TapNet  # noqa: F401  (import check)
    from .latent_factors import ARCH
    jobs = []
    for seed in seeds:
        base = 1000 * seed       # K2's model seeds (latent_factors.anchor_jobs)
        jobs.append((seed, 'A', 'supervised', ARCH['rep'], base, runs))
        jobs += [(seed, name, 'supervised', ARCH['rep'], base + 1 + j, runs)
                 for j, name in enumerate(K2_INDEPENDENT)]
    return jobs


def k2_unit(args):
    """One (seed, walk) in K2's world; saves pool-row features at checkpoints."""
    seed, walk, runs = args
    from .. import labelfree
    from ..latent_factors import make_objective as k2_objective
    from .labelfree_objectives import context, walk as lf_walk
    from .latent_factors import SOLVER, Seed
    k2runs = Path(runs) / 'k2'
    out = k2runs / f'seed{seed}' / f'walk_{walk}'
    if out.with_suffix('.json').exists():
        return str(out)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    s = Seed(seed, 'supervised')
    model = s.load(k2runs, 'A', 'supervised')
    theta0, run = flat(model)
    inputs = preserved_inputs(model, s.steer, s.pre, seed)
    output = lambda t: run(t, inputs)[0]  # noqa: E731
    target = output(theta0).detach()
    previous = [run(theta0, s.steer)[1].detach()]
    spec = K2_WALKS[walk]
    if spec.startswith('readout:'):
        steer_t = {k: targets(s.world['tasks'][k][s.splits['steer']], v)
                   for k, v in K2_TASKS.items()}
        objective = k2_objective(run, s.steer, spec, steer_targets=steer_t)
    else:
        objective = labelfree.make_objective(spec, run, context(s, run, theta0, previous, spec))
    gen = torch.Generator().manual_seed(9_000 + 100 * seed + sum(map(ord, walk)) % 97)
    start = time.perf_counter()
    _, saved, log, stopped = lf_walk(theta0, output, target, objective, steps=K2_STEPS,
                                     checkpoints=K2_CHECKPOINTS, generator=gen, accept='drift',
                                     state={'generator': torch.Generator().manual_seed(seed)},
                                     **SOLVER)
    wall = time.perf_counter() - start
    feats, diag = {}, []
    with torch.no_grad():
        ref_hold = run(theta0, s.hold)[0]
        for step in K2_CHECKPOINTS:
            th = saved[step]
            feats[f'f{step}'] = run(th, s.pool)[1].numpy().astype(np.float32)
            out_hold = run(th, s.hold)[0]
            diag.append(dict(step=step,
                             heldout_drift=float((out_hold - ref_hold).square().mean() / 2),
                             source_agreement=float((out_hold.argmax(1) == ref_hold.argmax(1))
                                                    .float().mean())))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix('.npz'), steps=np.array(K2_CHECKPOINTS), **feats)
    summary = dict(seed=seed, walk=walk, spec=spec, wall_seconds=wall, stopped_at=stopped,
                   accepted_fraction=float(np.mean([r['accepted'] for r in log])) if log else None,
                   mean_cg_residual=float(np.nanmean([r['cg_relative_residual'] or np.nan
                                                      for r in log])) if log else None,
                   checkpoints=diag)
    out.with_suffix('.json').write_text(json.dumps(summary, default=float))
    print(f'[k2] s{seed} {walk}: {wall:.0f}s drift {diag[-1]["heldout_drift"]:.1e} '
          f'agree {diag[-1]["source_agreement"]:.3f}', flush=True)
    return str(out)


# ------------------------------------------------------------------ measurement

class TaskProber:
    """Cheap ridge probes (anchor) vs (anchor + member) on paired resplits for several tasks."""

    def __init__(self, tasks, seed):
        from .h2_pareto import probe_splits as stratified_splits
        from .strong_anchor import regression_splits
        self.tasks, self.seed = tasks, seed
        self.splits = {}
        for name, (y, kind, _) in tasks.items():
            make = stratified_splits if kind == 'clf' else (
                lambda yy, sd, r, b: regression_splits(len(yy), sd, r, b))
            self.splits[name] = make(y, seed, PROBE_REPEATS, PROBE_BUDGET)

    def score(self, blocks, name):
        """Mean score per budget: tuned logistic probe (binary tasks, protocol v2),
        one-hot ridge classifier (multiclass), clipped tuned ridge R² (regression)."""
        from ..evaluation import tuned_probe
        from .strong_anchor import tuned_ridge
        y, kind, _ = self.tasks[name]
        binary = kind == 'clf' and len(np.unique(y)) == 2
        out = {}
        for budget, which in (('full', 0), (f'l{PROBE_BUDGET}', 2)):
            vals = []
            for split in self.splits[name]:
                tr, te = split[which], split[1]
                a, b = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
                if binary:
                    vals.append(tuned_probe(a, b, y[tr], y[te], seed=self.seed)['accuracy'])
                elif kind == 'clf':
                    vals.append(ridge_classifier(a, b, y[tr], y[te]))
                else:
                    vals.append(tuned_ridge(a, b, y[tr], y[te], clip=True)['r2'])
            out[budget] = float(np.mean(vals))
        return out


def ridge_classifier(train_blocks, test_blocks, y_train, y_test):
    """One-hot ridge classifier (round 4's, with the class priors added back before argmax)."""
    from sklearn.linear_model import RidgeCV
    from ..evaluation import BlockTransform
    from .strong_anchor import ALPHAS
    tf = BlockTransform().fit(train_blocks)
    xtr, xte = tf.transform(train_blocks), tf.transform(test_blocks)
    xte = np.clip(xte, xtr.min(axis=0), xtr.max(axis=0))
    classes = np.unique(y_train)
    onehot = (y_train[:, None] == classes[None, :]).astype(float)
    prior = onehot.mean(0)
    model = RidgeCV(alphas=ALPHAS).fit(xtr, onehot - prior)
    return float((classes[(model.predict(xte) + prior).argmax(1)] == y_test).mean())


def measure_members(anchor, members, tasks, seed):
    """Alignment and probe gain for each member (dict label -> features) and task."""
    prober = TaskProber(tasks, seed)
    base = {t: prober.score([anchor], t) for t in tasks}
    out = {'anchor_probe': base, 'members': {}}
    for label, f in members.items():
        rec = {}
        for t, (y, kind, _) in tasks.items():
            ymat = alignment.target_matrix(y, kind)
            al = alignment.residual_alignment(f, anchor, ymat, splits=ALIGN_SPLITS,
                                              permutations=PERMUTATIONS, seed=seed)
            sc = prober.score([anchor, f], t)
            al['probe'] = sc
            al['probe_gain'] = {k: sc[k] - base[t][k] for k in sc}
            rec[t] = al
        out['members'][label] = rec
    return out


def measure_table_unit(args):
    setup, seed, runs, out_dir = args
    path = Path(out_dir) / 'raw' / f'tables_{setup}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    from .long_walks import SETUPS, load_anchor, setup_data
    from .strong_anchor import Prober
    d = setup_data(setup, seed)
    table = SETUPS[setup][0]
    prober = Prober(d['task'], seed, repeats=1)
    cols = d['pool'].shape[1]
    anchor = prober.features(load_anchor(setup, seed, 0, cols)[0])
    tasks = table_tasks(table, seed, prober.idx)
    members = {}
    for i in TABLE_INDEPENDENT:
        members[f'independent{i}'] = prober.features(load_anchor(setup, seed, i, cols)[0])
    walks = {}
    for walk in TABLE_WALKS:
        base = Path(runs) / 'tables' / f'{setup}_s{seed}_{walk}'
        z = np.load(base.with_suffix('.npz'))
        for i, step in enumerate(z['steps']):
            if step == 0:
                continue
            members[f'{walk}@{int(step)}'] = z[f'f{i}']
        walks[walk] = json.loads(base.with_suffix('.json').read_text())['records']
    res = measure_members(anchor, members, tasks, seed)
    res.update(arm='tables', setup=setup, seed=seed,
               tasks={k: dict(kind=v[1], note=v[2]) for k, v in tasks.items()},
               walk_records={w: [{k: r.get(k) for k in ('step', 'heldout_teacher_mse', 'cka',
                                                        'affine_r2', 'novelty_vs_anchor',
                                                        'invisible_variance_share', 'wall_time')}
                                 for r in recs] for w, recs in walks.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, default=float))
    print(f'measured tables {setup} s{seed}', flush=True)
    return str(path)


def measure_k2_unit(args):
    seed, runs, out_dir = args
    path = Path(out_dir) / 'raw' / f'k2_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    from .latent_factors import Seed
    s = Seed(seed, 'supervised')
    k2runs = Path(runs) / 'k2'
    with torch.no_grad():
        anchor = s.load(k2runs, 'A', 'supervised')(s.pool)[1].numpy()
        members = {f'independent{j}': s.load(k2runs, name, 'supervised')(s.pool)[1].numpy()
                   for j, name in enumerate(K2_INDEPENDENT)}
    tasks = {k: (s.world['tasks'][k][s.splits['pool']], 'clf' if K2_TASKS[k] == 'clf' else 'reg',
                 'preserved (source factor)' if k == 's1' else 'discarded factor')
             for k in K2_PROBE_TASKS}
    walk_info = {}
    for walk in K2_WALKS:
        base = k2runs / f'seed{seed}' / f'walk_{walk}'
        z = np.load(base.with_suffix('.npz'))
        for step in z['steps']:
            members[f'{walk}@{int(step)}'] = z[f'f{int(step)}']
        walk_info[walk] = json.loads(base.with_suffix('.json').read_text())
    res = measure_members(anchor, members, tasks, seed)
    res.update(arm='k2', setup='k2-world', seed=seed,
               tasks={k: dict(kind=v[1], note=v[2]) for k, v in tasks.items()},
               walk_info=walk_info)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, default=float))
    print(f'measured k2 s{seed}', flush=True)
    return str(path)


# ------------------------------------------------------------------ main

def _run(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, jobs))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['anchors', 'walks', 'measure', 'analyze'])
    p.add_argument('--arms', nargs='+', default=['tables', 'k2'])
    p.add_argument('--setups', nargs='+', default=list(TABLE_SETUPS))
    p.add_argument('--walks', nargs='+', default=None)
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--runs', default=str(RUNS))
    p.add_argument('--out', default=str(OUT))
    a = p.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.stage == 'anchors':
        jobs = []
        if 'tables' in a.arms:
            from .long_walks import prepare_unit
            tj = [(s, seed, i) for s in a.setups for seed in a.seeds
                  for i in (0,) + TABLE_INDEPENDENT]
            tj.sort(key=lambda j: not j[0].startswith('strong'))
            jobs += [(prepare_unit, j) for j in tj]
        if 'k2' in a.arms:
            from .latent_factors import anchor_unit
            jobs += [(anchor_unit, j) for j in k2_anchor_jobs(str(Path(a.runs) / 'k2'), a.seeds)]
        _run(_call, jobs, a.workers)
    elif a.stage == 'walks':
        jobs = []
        if 'tables' in a.arms:
            jobs += [(table_unit, (s, seed, w, a.runs)) for s in a.setups for seed in a.seeds
                     for w in TABLE_WALKS if a.walks is None or w in a.walks]
        if 'k2' in a.arms:
            jobs += [(k2_unit, (seed, w, a.runs)) for seed in a.seeds for w in K2_WALKS
                     if a.walks is None or w in a.walks]
        # Longest first: strong-anchor steered walks.
        jobs.sort(key=lambda j: (j[0] is not table_unit or not j[1][0].startswith('strong'),
                                 j[1][-2] == 'random'))
        _run(_call, jobs, a.workers)
    elif a.stage == 'measure':
        jobs = []
        if 'tables' in a.arms:
            jobs += [(measure_table_unit, (s, seed, a.runs, a.out)) for s in a.setups
                     for seed in a.seeds]
        if 'k2' in a.arms:
            jobs += [(measure_k2_unit, (seed, a.runs, a.out)) for seed in a.seeds]
        _run(_call, jobs, a.workers)
    else:
        from .novelty_alignment_report import analyze
        analyze(Path(a.out))


def _call(job):
    fn, args = job
    return fn(args)


if __name__ == '__main__':
    main()
