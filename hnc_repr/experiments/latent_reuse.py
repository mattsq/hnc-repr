"""R6 driver: does HNC have a comparative advantage in a latent-reuse world?

Stages (each resumable; weights in runs/r6_latent_reuse, numbers in
results/r6_latent_reuse):

    python -m hnc_repr.experiments.latent_reuse nets  --world centre --seed 0 --rep 16
    python -m hnc_repr.experiments.latent_reuse gate  --world centre --seed 0
    python -m hnc_repr.experiments.latent_reuse adapt --world centre --seed 0 --rep 16 --kappa 10
    python -m hnc_repr.experiments.latent_reuse analyze

``nets`` pretrains, per (world, seed, rep): the anchor (source tasks, 100k
rows), an independent anchor (another seed), a joint multitask network (source
rows plus the aux rows, from scratch) and, for the gate only, an oracle
trained on source plus *target* tasks with 100k labels.

``adapt`` runs every adaptation method on the anchor and evaluates each
candidate: relative source drift on the aux validation rows and on the test
rows, aux validation readout (ridge from the embedding fitted on the aux
rows), and target ridge-probe R^2 at 16/32/64/128 labels (20 resplits, the same
subsets for every candidate) and with the whole pool. Fixed references
(raw columns, random features, anchor layers, adapters, independent and joint
networks) are evaluated once per config.

``analyze`` selects, per method family and relative-drift threshold, the
candidate with the best aux validation readout among those whose validation
drift is within the threshold (target labels never select), and writes
summary.json and tables.md.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from .. import adaptation as ad
from ..latent_factors import flat, load_theta
from ..reuse_world import (features, make_world, output_scales, r2_columns, random_relu_features,
                           ridge_probe_scores, splits, train_regressor)

WORLDS = {'centre': ('high', 'high'), 'lownl': ('low', 'high'), 'mednl': ('medium', 'high'),
          'lowrel': ('high', 'low')}
RUNS = 'runs/r6_latent_reuse'
OUT = 'results/r6_latent_reuse'
BUDGETS = (16, 32, 64, 128)
THRESHOLDS = (1e-3, 3e-3, 1e-2, 3e-2)
PRETRAIN_STEPS = 8000
WALKS = ({'step_size': 0.25, 'rel_tolerance': 1e-3}, {'step_size': 0.5, 'rel_tolerance': 1e-2},
         {'step_size': 0.1, 'rel_tolerance': 3e-4})
# The third (strict) walk was added after the first configs ran; ``extra`` appends
# it to an existing raw result.
WALK_STEPS = 40
DISTILL = [(lam, lr) for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0) for lr in (1e-4, 3e-4)]
AUGLAG_EPS = (1e-3, 3e-3, 1e-2, 3e-2)


def load_world(name, seed):
    nl, rel = WORLDS[name]
    w = make_world(seed, nonlinearity=nl, relatedness=rel)
    return w, splits(len(w['x']), seed)


EVAL_SPLITS = ('aux', 'aux_val', 'pool', 'test')


def compact(w, s):
    """Keep only the evaluation rows (aux, aux_val, pool, test) to save memory.

    Returns a world dict restricted to those rows and split indices into it.
    """
    rows = np.concatenate([s[k] for k in EVAL_SPLITS])
    out = {k: w[k][rows] for k in ('x', 'u', 'source', 'aux', 'target')}
    out['config'] = w['config']
    pos, start = {}, 0
    for k in EVAL_SPLITS:
        pos[k] = np.arange(start, start + len(s[k]))
        start += len(s[k])
    return out, pos


def net_path(world, seed, rep, kind):
    return os.path.join(RUNS, 'nets', f'{world}_s{seed}_d{rep}_{kind}.pt')


def stage_nets(world, seed, rep, steps=PRETRAIN_STEPS):
    w, s = load_world(world, seed)
    x = w['x']
    p = s['pretrain']
    os.makedirs(os.path.join(RUNS, 'nets'), exist_ok=True)
    aux_rows = np.concatenate([s['aux']])
    jobs = {
        'anchor': lambda: train_regressor(x[p], w['source'][p], rep=rep, steps=steps, seed=seed),
        'indep': lambda: train_regressor(x[p], w['source'][p], rep=rep, steps=steps,
                                         seed=seed + 100),
        'oracle': lambda: train_regressor(x[p], np.concatenate([w['source'], w['target']], 1)[p],
                                          rep=rep, steps=steps, seed=seed),
    }

    def joint():
        rows = np.concatenate([p, aux_rows])
        y = np.full((len(rows), w['source'].shape[1] + w['aux'].shape[1]), np.nan)
        y[:len(p), :w['source'].shape[1]] = w['source'][p]
        y[len(p):, w['source'].shape[1]:] = w['aux'][aux_rows]
        y[len(p):, :w['source'].shape[1]] = w['source'][aux_rows]
        return train_regressor(x[rows], y, rep=rep, steps=steps, seed=seed)
    jobs['joint'] = joint
    for kind, fn in jobs.items():
        path = net_path(world, seed, rep, kind)
        if os.path.exists(path):
            continue
        model, info = fn()
        torch.save({'model': model, 'info': info}, path)
        print(world, seed, rep, kind, info, flush=True)


def _load(world, seed, rep, kind):
    return torch.load(net_path(world, seed, rep, kind), weights_only=False)


def _probe(feat, w, s, resplits=20):
    P, T = s['pool'], s['test']
    r = ridge_probe_scores(feat[P], w['target'][P], feat[T], w['target'][T], BUDGETS,
                           resplits=resplits)
    full = ridge_probe_scores(feat[P], w['target'][P], feat[T], w['target'][T], [len(P)],
                              resplits=1)
    out = {str(b): v[0] for b, v in r.items()}
    out['full'] = full[len(P)][0]
    out['per_task_64'] = r[64][1]
    return out


def _aux_readout(feat, w, s):
    A, V = s['aux'], s['aux_val']
    return ridge_probe_scores(feat[A], w['aux'][A], feat[V], w['aux'][V], [len(A)],
                              resplits=1)[len(A)][0]


def reference_sets(world, seed, rep, w, s):
    """Fixed feature sets (numpy, all rows) and their metadata."""
    x = w['x'].numpy()
    anchor = _load(world, seed, rep, 'anchor')['model']
    o, z, taps = features(anchor, w['x'])
    rff = random_relu_features(x, 512, seed)
    sets = {'anchor': z, 'raw': x, 'rff512': rff, 'raw+rff': np.concatenate([x, rff], 1),
            'anchor+raw+rff': np.concatenate([z, x, rff], 1),
            'anchor_layers': np.concatenate(taps + [z], 1)}
    meta = {k: {'dims': v.shape[1], 'drift': 0.0} for k, v in sets.items()}
    for kind in ('indep', 'joint', 'oracle'):
        m = _load(world, seed, rep, kind)['model']
        zk = features(m, w['x'])[1]
        sets[kind] = zk
        meta[kind] = {'dims': rep}
    sets['anchor+indep'] = np.concatenate([z, sets['indep']], 1)
    meta['anchor+indep'] = {'dims': 2 * rep}
    h = np.concatenate(taps + [z], 1)
    for name, hidden in (('bottleneck', 0), ('adapter', 256)):
        adp, info = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], rep, hidden=hidden,
                                      seed=seed)
        sets[name] = ad.embed(adp, h)
        meta[name] = {'dims': rep, 'drift': 0.0, 'seconds': info['seconds'],
                      'extra_params': sum(p.numel() for p in adp.body.parameters())}
    sets['anchor+adapter'] = np.concatenate([z, sets['adapter']], 1)
    meta['anchor+adapter'] = {'dims': 2 * rep, 'drift': 0.0}
    return anchor, o, sets, meta


def stage_gate(world, seed, rep=16):
    w, s = compact(*load_world(world, seed))
    anchor, o, sets, meta = reference_sets(world, seed, rep, w, s)
    res = {'world': world, 'seed': seed, 'rep': rep,
           'source_test_r2': float(r2_columns(o[s['test']], w['source'][s['test']]).mean()),
           'sets': {}}
    for name, f in sets.items():
        res['sets'][name] = {**meta[name], 'target': _probe(f, w, s),
                             'aux_val': _aux_readout(f, w, s)}
        print(name, {k: round(v, 3) for k, v in res['sets'][name]['target'].items()
                     if k != 'per_task_64'}, flush=True)
    os.makedirs(os.path.join(OUT, 'gate'), exist_ok=True)
    with open(os.path.join(OUT, 'gate', f'{world}_s{seed}_d{rep}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


def stage_adapt(world, seed, rep, kappa, walk_steps=WALK_STEPS, quick=False, walks=None):
    torch.set_num_threads(1)
    w, s = compact(*load_world(world, seed))
    x = w['x']
    scales = output_scales(kappa, w['source'].shape[1])
    anchor, _, sets, meta = reference_sets(world, seed, rep, w, s)
    theta0, run = flat(anchor)
    rows = {k: x[s[k]] for k in ('aux', 'aux_val', 'pool', 'test')}
    with torch.no_grad():
        ref = {k: run(theta0, rows[k])[0] for k in ('aux_val', 'test')}
    allidx = {k: s[k] for k in ('aux', 'aux_val', 'pool', 'test')}

    def evaluate(theta):
        with torch.no_grad():
            outs = {k: run(theta, v) for k, v in rows.items()}
        feat = np.zeros((len(x), rep), dtype=np.float32)
        for k, idx in allidx.items():
            feat[idx] = outs[k][1].numpy()
        return {'drift_val': ad.relative_drift(outs['aux_val'][0], ref['aux_val'], scales),
                'drift_test': ad.relative_drift(outs['test'][0], ref['test'], scales),
                'source_test_r2': float(r2_columns(outs['test'][0].numpy(),
                                                   w['source'][s['test']]).mean()),
                'aux_val': _aux_readout(feat, w, s), 'target': _probe(feat, w, s)}

    result = {'world': world, 'seed': seed, 'rep': rep, 'kappa': kappa, 'references': {},
              'candidates': []}
    name = f'{world}_s{seed}_d{rep}_k{kappa:g}.json'
    path = os.path.join(OUT, 'raw', name)
    if walks is not None:  # append extra walks to an existing result
        result = json.load(open(path))
        sets = {}
    for name, f in sets.items():
        entry = {**meta[name], 'aux_val': _aux_readout(f, w, s), 'target': _probe(f, w, s)}
        if name in ('indep', 'joint', 'oracle'):
            m = _load(world, seed, rep, name)['model']
            with torch.no_grad():
                entry['drift_val'] = ad.relative_drift(m(rows['aux_val'])[0][:, :len(scales)],
                                                       ref['aux_val'], scales)
            entry['seconds'] = _load(world, seed, rep, name)['info']['train_seconds']
        result['references'][name] = entry
    xa, ya = rows['aux'], w['aux'][s['aux']]
    t0 = time.perf_counter()
    gens = []
    for cfg in (WALKS if walks is None else walks):
        for curv in (True, False):
            gens.append(('walk', ad.hnc_walk(anchor, xa, ya, scales, steps=walk_steps, every=5,
                                             curvature=curv, seed=seed, **cfg)))
    for lam, lr in ([] if walks is not None else [(0.0, 3e-4)] + DISTILL):
        gens.append(('ft', ad.finetune(anchor, xa, ya, scales, lam=lam, lr=lr, seed=seed)))
    for eps in (() if walks is not None else AUGLAG_EPS):
        gens.append(('ft', ad.finetune(anchor, xa, ya, scales, eps=eps, seed=seed)))
    if quick:
        gens = gens[:2]
    for _, gen in gens:
        for theta, m in gen:
            if m['step'] == 0 and (m['method'] != 'hnc' or walks is not None
                                   or len(result['candidates'])):
                continue  # the anchor itself is recorded once
            m.update(evaluate(theta))
            result['candidates'].append(m)
            print(m['method'], m.get('lam'), m.get('eps'), m.get('step_size'), m['step'],
                  f"drift {m['drift_val']:.2e} aux {m['aux_val']:.3f} "
                  f"t64 {m['target']['64']:.3f} t16 {m['target']['16']:.3f} "
                  f"{m['seconds']:.0f}s", flush=True)
    result['wall_seconds'] = result.get('wall_seconds', 0.0) + time.perf_counter() - t0
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(result, fh)


# ------------------------------------------------------------------ analysis

FAMILIES = ('hnc', 'hnc_nocurv', 'distill', 'auglag', 'auxft')


def select(cands, threshold):
    """Best aux-validation candidate with validation drift <= threshold (or None)."""
    ok = [c for c in cands if c['drift_val'] <= threshold]
    return max(ok, key=lambda c: c['aux_val']) if ok else None


def family_table(result):
    """Per family and threshold: the selected candidate's numbers."""
    cands = result['candidates']
    anchor = next(c for c in cands if c['method'] == 'hnc' and c['step'] == 0)
    out = {}
    for fam in FAMILIES:
        pool = [anchor] + [c for c in cands if c['method'] == fam]
        total = {}
        for c in pool:  # construction time of the family: sum of each run's final seconds
            key = (c.get('lam'), c.get('eps'), c.get('lr'), c.get('step_size'))
            total[key] = max(total.get(key, 0.0), c['seconds'])
        out[fam] = {'family_seconds': sum(total.values())}
        for th in THRESHOLDS:
            c = select(pool, th)
            out[fam][f'{th:g}'] = None if c is None else {
                'target': {k: v for k, v in c['target'].items() if k != 'per_task_64'},
                'drift_val': c['drift_val'], 'drift_test': c['drift_test'],
                'aux_val': c['aux_val'], 'seconds': c['seconds'], 'step': c['step'],
                'lam': c.get('lam'), 'eps': c.get('eps'), 'is_anchor': c is anchor}
    return out


def _diff(runs, th, budget, a, b):
    """Per-seed target difference a - b (b may be a family or 'best' of distill/auglag)."""
    out = []
    for r in runs:
        fa = r['families'][a][f'{th:g}']
        if b == 'best':
            opts = [r['families'][f][f'{th:g}'] for f in ('distill', 'auglag')]
            vb = max((o for o in opts if o is not None), key=lambda o: o['aux_val'])
            vb = vb['target'][budget]
        elif b in r['families']:
            vb = r['families'][b][f'{th:g}']['target'][budget]
        else:
            vb = r['references'][b]['target'][budget]
        out.append(fa['target'][budget] - vb)
    return np.array(out)


def envelope_lines(files):
    """Diagnostic only: the best target score any candidate reaches within each drift
    threshold (selected by the target itself, so optimistic for every family)."""
    rows = {}
    for f in files:
        r = json.load(open(f))
        key = f"{r['world']}_d{r['rep']}_k{r['kappa']:g}"
        anchor = r['candidates'][0]
        for th in THRESHOLDS:
            for fam, members in (('hnc', ('hnc',)), ('FT', ('distill', 'auglag'))):
                pool = [anchor] + [c for c in r['candidates'] if c['method'] in members
                                   and c['drift_val'] <= th]
                for b in ('16', '64'):
                    rows.setdefault((key, th, fam, b), []).append(
                        max(c['target'][b] for c in pool))
    lines = ['## Reachable envelope (diagnostic, target-selected)', '',
             'Best target R2 any candidate of the family reaches within the drift threshold '
             '(mean over seeds). Not a fair comparison: it shows what each method *can* '
             'reach, separating reachability from selection.', '',
             '| config | drift <= | HNC @16 | FT @16 | HNC @64 | FT @64 |', '|---|---|---|---|---|---|']
    keys = sorted({(k, th) for k, th, _, _ in rows})
    for k, th in keys:
        v = lambda fam, b: np.mean(rows[(k, th, fam, b)])  # noqa: E731
        lines.append(f'| {k} | {th:g} | {v("hnc", "16"):.3f} | {v("FT", "16"):.3f} | '
                     f'{v("hnc", "64"):.3f} | {v("FT", "64"):.3f} |')
    return lines + ['']


def comparison_lines(summary):
    """Paired HNC differences per config and drift threshold (mean +- standard error)."""
    lines = ['## HNC minus controls at matched drift', '',
             'Paired over seeds, mean (standard error) of target R2 differences. '
             '"best FT" = tuned distillation or augmented Lagrangian, whichever has the '
             'higher aux validation readout (target labels never select).', '',
             '| config | drift <= | vs best FT @16 | vs best FT @64 | vs no-curvature @64 |'
             ' vs adapter @16 | vs adapter @64 |', '|---|---|---|---|---|---|---|']
    def fmt(d):
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        return f'{d.mean():+.3f} ({se:.3f})'
    for key, runs in summary.items():
        for th in THRESHOLDS:
            try:
                cells = [fmt(_diff(runs, th, '16', 'hnc', 'best')),
                         fmt(_diff(runs, th, '64', 'hnc', 'best')),
                         fmt(_diff(runs, th, '64', 'hnc', 'hnc_nocurv')),
                         fmt(_diff(runs, th, '16', 'hnc', 'adapter')),
                         fmt(_diff(runs, th, '64', 'hnc', 'adapter'))]
            except (TypeError, ValueError):
                continue
            lines.append(f'| {key} | {th:g} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def stage_analyze():
    files = sorted(glob.glob(os.path.join(OUT, 'raw', '*.json')))
    summary = {}
    for f in files:
        r = json.load(open(f))
        key = f"{r['world']}_d{r['rep']}_k{r['kappa']:g}"
        summary.setdefault(key, []).append({'seed': r['seed'], 'families': family_table(r),
                                            'references': {k: {'target': {
                                                kk: vv for kk, vv in v['target'].items()
                                                if kk != 'per_task_64'},
                                                'dims': v.get('dims'),
                                                'drift_val': v.get('drift_val'),
                                                'aux_val': v.get('aux_val')}
                                                for k, v in r['references'].items()}})
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    lines = ['# R6 tables (generated by `latent_reuse analyze`)', '']
    for key, runs in summary.items():
        lines += [f'## {key} ({len(runs)} seeds)', '',
                  'Target R2 (mean over seeds; target tasks never touch adaptation). '
                  'Selected per family by aux validation readout within the drift threshold.', '',
                  '| method | drift <= | 16 | 32 | 64 | 128 | full | val drift | test drift |'
                  ' seconds |', '|---|---|---|---|---|---|---|---|---|---|']
        for fam in FAMILIES:
            for th in THRESHOLDS:
                sel = [r['families'][fam][f'{th:g}'] for r in runs]
                if any(v is None for v in sel):
                    continue
                m = lambda k: np.mean([v['target'][k] for v in sel])  # noqa: E731
                lines.append(f"| {fam} | {th:g} | " + ' | '.join(
                    f'{m(k):.3f}' for k in ('16', '32', '64', '128', 'full'))
                    + f" | {np.mean([v['drift_val'] for v in sel]):.1e}"
                    f" | {np.mean([v['drift_test'] for v in sel]):.1e}"
                    f" | {np.mean([v['seconds'] for v in sel]):.0f} |")
        lines += ['', '| reference | dims | 16 | 32 | 64 | 128 | full | val drift |',
                  '|---|---|---|---|---|---|---|---|']
        for name in runs[0]['references']:
            vals = [r['references'][name] for r in runs]
            m = lambda k: np.mean([v['target'][k] for v in vals])  # noqa: E731
            dv = [v['drift_val'] for v in vals if v['drift_val'] is not None]
            lines.append(f"| {name} | {vals[0]['dims']} | " + ' | '.join(
                f'{m(k):.3f}' for k in ('16', '32', '64', '128', 'full'))
                + (f' | {np.mean(dv):.1e} |' if dv else ' | 0 |'))
        lines.append('')
    lines += comparison_lines(summary)
    lines += envelope_lines(files)
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('nets', 'gate', 'adapt', 'extra', 'analyze'))
    ap.add_argument('--world', default='centre', choices=tuple(WORLDS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rep', type=int, default=16)
    ap.add_argument('--kappa', type=float, default=10.0)
    ap.add_argument('--walk-steps', type=int, default=WALK_STEPS)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    if a.stage == 'nets':
        stage_nets(a.world, a.seed, a.rep)
    elif a.stage == 'gate':
        stage_gate(a.world, a.seed, a.rep)
    elif a.stage == 'adapt':
        stage_adapt(a.world, a.seed, a.rep, a.kappa, a.walk_steps)
    elif a.stage == 'extra':
        stage_adapt(a.world, a.seed, a.rep, a.kappa, a.walk_steps, walks=WALKS[2:])
    else:
        stage_analyze()


if __name__ == '__main__':
    main()
