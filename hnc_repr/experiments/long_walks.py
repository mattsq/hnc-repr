"""K4: long continuation walks with paper-style acceptance.

Treats HNC as numerical continuation: walks of up to 1,000 steps (small
anchor) or 500 steps (F3 strong anchor), with diagnostics at checkpoints
(``hnc_repr.walks``), compared with the dissimilarity between independently
pretrained anchors of the same recipe on the same data.

Setups:
    small-synthetic   round 1 anchor (width 64, embedding 16, linear heads, 300 steps)
    strong-synthetic  F3 recipe for large tables (width 256, MLP heads, up to 10k steps)
    strong-adult      the same recipe on adult

Usage:
    python -m hnc_repr.experiments.long_walks prepare --workers 4
    python -m hnc_repr.experiments.long_walks walks --workers 4 [--setups ...] [--seeds ...]
    python -m hnc_repr.experiments.long_walks analyze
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

from ..pretraining import PretrainConfig, make_encoder, pretrain_strong
from ..tabular import TabularEncoder, corrupt, pretrain
from ..walks import Diagnostics, WalkConfig, pairwise_similarity, run_walk, spectrum_summary, \
    decoder_metric, split_functional
from .strong_anchor import Prober, load_task

OUT = Path('results/k4_long_walks')
CACHE = Path('runs/k4/anchors')
SETUPS = {'small-synthetic': ('synthetic', 'small'),
          'strong-synthetic': ('synthetic', 'strong'),
          'strong-adult': ('adult', 'strong')}
# F3 stage 1 selection for the large size class (results/f3_strong_anchor/stage1/selection.json).
STRONG = dict(steps=10000, width=256, balanced_mask=False, heads='mlp')
INDEPENDENT = 4                     # independent anchors besides the seed's own anchor
STEERING_SIZE = 256
CORRUPTION = 0.3
PROBE_REPEATS = 5
SOLVERS = {'fix1e-2': dict(damping=1e-2, cg_steps=50),
           'rel1e-3': dict(relative_damping=1e-3, cg_steps=100)}


def walk_grid(kind, objectives=('random', 'residual', 'logdet'), solvers=tuple(SOLVERS)):
    steps = 1000 if kind == 'small' else 500
    out = []
    for solver in solvers:
        for obj in objectives:
            for accept in (('drift',) if obj == 'random' else ('objective', 'drift')):
                out.append(dict(objective=obj, accept=accept, steps=steps, **SOLVERS[solver]))
    return out


# ------------------------------------------------------------------ data and anchors

def setup_data(setup, seed):
    table, kind = SETUPS[setup]
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:STEERING_SIZE], x[parts[2]]
    gen = torch.Generator().manual_seed(seed + 42)
    sc, _ = corrupt(steer, pool, CORRUPTION, gen)
    hc, hm = corrupt(hold, pool, CORRUPTION, gen)
    return dict(task=task, kind=kind, pool=pool, steer=steer, steer_inputs=torch.cat([steer, sc]),
                hold=hold, hold_corrupt=hc, hold_mask=hm)


def _build(kind, columns):
    if kind == 'small':
        return TabularEncoder(columns, 64, 16)
    return make_encoder(columns, STRONG['width'], 16, 2, STRONG['heads'])


def train_anchor(kind, pool, seed):
    start = time.perf_counter()
    if kind == 'small':
        model = pretrain(pool, 64, 16, 300, seed, CORRUPTION)
    else:
        model, _ = pretrain_strong(pool, PretrainConfig(seed=seed, **STRONG))
    return model, time.perf_counter() - start


def anchor_path(setup, seed, index):
    return CACHE / f'{setup}_s{seed}_{index}.pt'


def load_anchor(setup, seed, index, columns):
    """Anchor ``index`` (0 = the seed's anchor, 1.. = independent) from the local cache."""
    kind = SETUPS[setup][1]
    model = _build(kind, columns)
    blob = torch.load(anchor_path(setup, seed, index), weights_only=False)
    model.load_state_dict(blob['state'])
    return model.eval(), blob['wall_time']


def pretrain_seed(index, seed):
    """Anchor 0 uses the seed itself; independent anchor i uses seed + 100 + i (as in F3)."""
    return seed if index == 0 else seed + 100 + index - 1


# ------------------------------------------------------------------ units

def prepare_unit(args):
    setup, seed, index = args
    path = anchor_path(setup, seed, index)
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    d = setup_data(setup, seed)
    model, wall = train_anchor(d['kind'], d['pool'], pretrain_seed(index, seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state': model.state_dict(), 'wall_time': wall}, path)
    print(f'prepared {setup} s{seed} #{index} in {wall:.0f}s', flush=True)
    return str(path)


def calibration_unit(args):
    setup, seed, out = args
    path = Path(out) / 'raw' / f'calibration_{setup}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    d = setup_data(setup, seed)
    cols = d['pool'].shape[1]
    models, walls = zip(*[load_anchor(setup, seed, i, cols) for i in range(INDEPENDENT + 1)])
    prober = Prober(d['task'], seed, repeats=PROBE_REPEATS)
    with torch.no_grad():
        embs = [m(d['hold'])[1].numpy() for m in models]
        feats = [prober.features(m) for m in models]
    diags = []
    for m in models:
        ref = Diagnostics(m, split_functional(m)[0], d['hold'], d['hold_corrupt'], d['hold_mask'])
        base = ref(ref.theta0)
        diags.append(dict(decoder=ref.anchor_spec, reconstruction_mse=base['reconstruction_mse'],
                          mask_auroc=base['mask_auroc']))
    # The anchor's diagnostics evaluated at each independent model's outputs: how far an
    # independent model is from the anchor's function (the "drift" of an independent model).
    anchor_diag = Diagnostics(models[0], split_functional(models[0])[0], d['hold'],
                              d['hold_corrupt'], d['hold_mask'])
    with torch.no_grad():
        ind_mse = [float((m(anchor_diag.hx)[0] - anchor_diag.teacher).square().mean())
                   for m in models[1:]]
    res = dict(setup=setup, seed=seed, pretrain_wall_time=list(walls),
               parameters=int(split_functional(models[0])[0].numel()),
               pairs=pairwise_similarity(embs), anchors=diags,
               independent_teacher_mse=ind_mse,
               probe=dict(raw=prober.score([prober.x.numpy()]),
                          anchor=prober.score(feats[:1]),
                          anchor_plus_independent=[prober.score([feats[0], f]) for f in feats[1:3]],
                          duplicate=prober.score([feats[0], feats[0]])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print(f'calibration {setup} s{seed} done', flush=True)
    return str(path)


def walk_unit(args):
    setup, seed, spec, out = args
    cfg = WalkConfig(seed=seed, **spec)
    path = Path(out) / 'raw' / f'walk_{setup}_s{seed}_{cfg.label()}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    d = setup_data(setup, seed)
    model, _ = load_anchor(setup, seed, 0, d['pool'].shape[1])
    theta0, encode, _ = split_functional(model)
    diag = Diagnostics(model, theta0, d['hold'], d['hold_corrupt'], d['hold_mask'])
    prober = Prober(d['task'], seed, repeats=PROBE_REPEATS)
    with torch.no_grad():
        anchor_feats = prober.features(model)

    def probe(theta):
        with torch.no_grad():
            member = encode(theta, prober.x).numpy()
        return prober.score([anchor_feats, member])

    logf = lambda s: print(f'[{setup} s{seed}] {s}', flush=True)  # noqa: E731
    res = run_walk(model, d['steer'], d['steer_inputs'], diag, cfg, probe=probe, log=logf)
    res.update(setup=setup, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return str(path)


def _run(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'calibrate', 'walks', 'analyze'])
    p.add_argument('--setups', nargs='+', default=list(SETUPS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--objectives', nargs='+', default=['random', 'residual', 'logdet'])
    p.add_argument('--strong-objectives', nargs='+', default=['random', 'residual'],
                   help='objectives for the strong-anchor setups (logdet pruned for time)')
    p.add_argument('--solvers', nargs='+', default=list(SOLVERS))
    p.add_argument('--steps', type=int, default=None, help='override walk length (smoke runs)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.stage == 'prepare':
        jobs = [(s, seed, i) for s in a.setups for seed in a.seeds for i in range(INDEPENDENT + 1)]
        # Strong anchors first so the long jobs start early.
        jobs.sort(key=lambda j: SETUPS[j[0]][1] != 'strong')
        _run(prepare_unit, jobs, a.workers)
    elif a.stage == 'calibrate':
        _run(calibration_unit, [(s, seed, a.out) for s in a.setups for seed in a.seeds], a.workers)
    elif a.stage == 'walks':
        jobs = []
        for s in a.setups:
            kind = SETUPS[s][1]
            objs = a.objectives if kind == 'small' else a.strong_objectives
            for spec in walk_grid(kind, tuple(objs), tuple(a.solvers)):
                if a.steps:
                    spec['steps'] = a.steps
                for seed in a.seeds:
                    jobs.append((s, seed, spec, a.out))
        # Longest first: strong walks, then small.
        jobs.sort(key=lambda j: SETUPS[j[0]][1] != 'strong')
        _run(walk_unit, jobs, a.workers)
    else:
        from .long_walks_report import analyze
        analyze(Path(a.out))


if __name__ == '__main__':
    main()
