"""T3 driver: do residual-prediction feature banks beat a single wider adapter?

Stages (resumable; anchors in runs/r6_latent_reuse/nets, shared with R6;
numbers in results/r7_residual_banks):

    python -m hnc_repr.experiments.residual_banks nets --world centre --seed 0
    python -m hnc_repr.experiments.residual_banks run  --world centre --seed 0 --aux 24
    python -m hnc_repr.experiments.residual_banks analyze

``nets`` pretrains only the R6 anchor (source tasks, 100k rows, d16, 8000 steps).

``run`` uses the anchor's concatenated layers (4 x 256 GELU taps + 16-dim
embedding) on the R6 world's evaluation rows. ``--aux 6`` uses the R6 aux tasks;
``--aux N`` adds N - 6 further random aux tasks on the same latents. For each
adapter type (linear bottleneck, MLP with 256 hidden units) and each bank shape
(members x width), it builds:

* the residual bank, the independent bank (same members, all fitted on the aux
  tasks with different seeds; member 1 is identical to the residual bank's),
* one wide adapter with the bank's total width,

and probes every bank prefix and the wide adapter on the 8 held-out target
tasks (ridge, 16/32/64/128 labels, 20 resplits, the R6 protocol).

``analyze`` writes summary.json and tables.md (means and paired differences
over seeds).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .. import residual_banks as rb
from ..reuse_world import features, train_regressor
from . import latent_reuse as lr

OUT = 'results/r7_residual_banks'
SHAPES = ((4, 4), (4, 8), (4, 16))  # (members, width): total 16, 32 and 64
TYPES = {'linear': 0, 'mlp': 256}


def stage_nets(world, seed, rep=16, steps=lr.PRETRAIN_STEPS):
    path = lr.net_path(world, seed, rep, 'anchor')
    if os.path.exists(path):
        print('exists', path)
        return
    w, s = lr.load_world(world, seed)
    p = s['pretrain']
    model, info = train_regressor(w['x'][p], w['source'][p], rep=rep, steps=steps, seed=seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'model': model, 'info': info}, path)
    print(world, seed, rep, 'anchor', info, flush=True)


def aux_tasks(w, world, seed, n_aux):
    y = w['aux']
    if n_aux > y.shape[1]:
        rel = lr.WORLDS[world][1]
        y = np.concatenate([y, rb.extra_aux_tasks(seed, w['u'], n_aux - y.shape[1], rel)], 1)
    return y[:, :n_aux]


def _probe(feat, w, s):
    out = lr._probe(feat, w, s)
    return {k: v for k, v in out.items()}


def stage_run(world, seed, n_aux, quick=False, aux_rows=4000):
    w, s = lr.load_world(world, seed)
    if aux_rows > len(s['aux']):
        # More aux labels: borrow rows from the pretraining split (they carry only
        # source labels in pretraining; their aux labels are new to the anchor).
        s = {**s, 'aux': np.concatenate([s['aux'], s['pretrain'][:aux_rows - len(s['aux'])]])}
    w, s = lr.compact(w, s)
    anchor = torch.load(lr.net_path(world, seed, 16, 'anchor'), weights_only=False)['model']
    _, z, taps = features(anchor, w['x'])
    h = np.concatenate(taps + [z], 1)
    y = aux_tasks(w, world, seed, n_aux)
    w = {**w, 'aux': y}
    A, V = s['aux'], s['aux_val']
    fit = {'steps': 300 if quick else 3000}
    res = {'world': world, 'seed': seed, 'n_aux': n_aux, 'aux_rows': int(len(A)), 'quick': quick,
           'refs': {}, 'cells': {}}
    # Aux readout predictions from the anchor layers (a cheap task-prior-style
    # control: the target probe sees the aux tasks' fitted values).
    aux_pred = rb.ridge_fit_predict(h[A], y[A], h)
    for name, f in (('anchor_emb', z), ('anchor_layers', h), ('aux_predictions', aux_pred),
                    ('anchor_emb+aux_predictions', np.concatenate([z, aux_pred], 1))):
        res['refs'][name] = {'dims': f.shape[1], 'target': _probe(f, w, s),
                             'aux_val': lr._aux_readout(f, w, s)}
    shapes = SHAPES[:1] if quick else SHAPES
    for tname, hidden in TYPES.items():
        for members, width in shapes:
            key = f'{tname}_{members}x{width}'
            cell = {}
            for method in ('residual', 'independent', 'residual_from_anchor'):
                builder = rb.independent_bank if method == 'independent' else rb.residual_bank
                extra = {'init': (z[A], z[V])} if method == 'residual_from_anchor' else {}
                bank, stages = builder(h[A], y[A], h[V], y[V], members, width, hidden=hidden,
                                       seed=seed, **extra, **fit)
                feats = rb.bank_features(bank, h)
                base = z if method == 'residual_from_anchor' else h[:, :0]
                for k, st in enumerate(stages):
                    st['target'] = _probe(np.concatenate([base, feats[:, :(k + 1) * width]], 1),
                                          w, s)
                    st['dims'] += base.shape[1]
                cell[method] = stages
                print(world, seed, n_aux, key, method,
                      [(round(st['aux_val_r2'], 3), round(st['target']['16'], 3),
                        round(st['target']['64'], 3)) for st in stages], flush=True)
            wide, info = rb.fit_adapter(h[A], y[A], h[V], y[V], members * width, hidden=hidden,
                                        seed=seed, **fit)
            fw = rb.embed(wide, h)
            cell['wide'] = {'dims': fw.shape[1], **info,
                            'aux_val_r2': rb.r2(rb.ridge_fit_predict(fw[A], y[A], fw[V]), y[V]),
                            'target': _probe(fw, w, s)}
            print(world, seed, n_aux, key, 'wide', round(cell['wide']['aux_val_r2'], 3),
                  round(cell['wide']['target']['16'], 3), round(cell['wide']['target']['64'], 3),
                  flush=True)
            res['cells'][key] = cell
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    tag = ('' if aux_rows == 4000 else f'_rows{aux_rows}') + ('_quick' if quick else '')
    with open(os.path.join(OUT, 'raw', f'{world}_s{seed}_aux{n_aux}{tag}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


def stage_crossfit(world, seed, n_aux, folds=2, shapes=((4, 8), (4, 16))):
    """Residual banks with member-level cross-fitting (``rb.crossfit_residual_bank``)."""
    w, s = lr.compact(*lr.load_world(world, seed))
    anchor = torch.load(lr.net_path(world, seed, 16, 'anchor'), weights_only=False)['model']
    _, z, taps = features(anchor, w['x'])
    h = np.concatenate(taps + [z], 1)
    y = aux_tasks(w, world, seed, n_aux)
    w = {**w, 'aux': y}
    A, V = s['aux'], s['aux_val']
    res = {'world': world, 'seed': seed, 'n_aux': n_aux, 'folds': folds, 'cells': {}}
    for tname, hidden in TYPES.items():
        for members, width in shapes:
            key = f'{tname}_{members}x{width}'
            bank, stages = rb.crossfit_residual_bank(h[A], y[A], h[V], y[V], members, width,
                                                     hidden=hidden, seed=seed, folds=folds)
            feats = rb.bank_features(bank, h)
            for k, st in enumerate(stages):
                st['target'] = _probe(feats[:, :(k + 1) * width], w, s)
            res['cells'][key] = stages
            print(world, seed, n_aux, key, 'crossfit',
                  [(round(st['aux_val_r2'], 3), round(st['fit_target_var'], 3),
                    round(st['target']['16'], 3), round(st['target']['64'], 3))
                   for st in stages], flush=True)
    os.makedirs(os.path.join(OUT, 'crossfit'), exist_ok=True)
    with open(os.path.join(OUT, 'crossfit', f'{world}_s{seed}_aux{n_aux}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


BUD = ('16', '32', '64', '128')
MIN_GAIN = 0.005


def selected(stages, min_gain=MIN_GAIN):
    """Greedy stopping on aux labels only: add the next member while it raises aux val R^2 by ``min_gain``."""
    k = 0
    while k + 1 < len(stages) and stages[k + 1]['aux_val_r2'] - stages[k]['aux_val_r2'] >= min_gain:
        k += 1
    return stages[k]


def _mean_se(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def stage_analyze():
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, 'raw', '*.json'))):
        if f.endswith('_quick.json'):
            continue
        r = json.load(open(f))
        runs.setdefault((r['world'], r['n_aux'], r.get('aux_rows', 4000)), []).append(r)
    summary, lines = {}, ['# T3 residual feature banks: tables', '',
                          'Generated by `python -m hnc_repr.experiments.residual_banks analyze`. '
                          'Target R² (mean over 8 target tasks, 20 resplits, then seeds; '
                          'standard error over seeds in brackets).', '']
    for (world, n_aux, rows_), rs in sorted(runs.items()):
        lines += [f'## {world} world, {n_aux} aux tasks, {rows_} aux rows ({len(rs)} seeds)', '']
        lines += ['| set | dims | aux val R² | ' + ' | '.join(f'@{b}' for b in BUD) + ' |',
                  '|---|---|---|' + '---|' * len(BUD)]
        rows = {}
        for name in rs[0]['refs']:
            rows[name] = [r['refs'][name] for r in rs]
        for key in rs[0]['cells']:
            members = len(rs[0]['cells'][key]['residual'])
            for method in ('residual', 'residual_from_anchor', 'independent'):
                for k in range(members):
                    if k == 0 and method == 'independent':
                        continue  # identical to residual member 1
                    lab = (f'{key} {method} [{k + 1}]' if k or method != 'residual'
                           else f'{key} first member')
                    rows[lab] = [{**r['cells'][key][method][k],
                                  'aux_val': r['cells'][key][method][k]['aux_val_r2']}
                                 for r in rs]
            for method in ('residual', 'residual_from_anchor', 'independent'):
                rows[f'{key} {method} (aux-selected size)'] = [
                    {**selected(r['cells'][key][method]),
                     'aux_val': selected(r['cells'][key][method])['aux_val_r2']} for r in rs]
            rows[f'{key} wide'] = [{**r['cells'][key]['wide'],
                                    'aux_val': r['cells'][key]['wide']['aux_val_r2']} for r in rs]
        table = {}
        for lab, recs in rows.items():
            av = _mean_se([q['aux_val'] for q in recs])
            tg = {b: _mean_se([q['target'][b] for q in recs]) for b in BUD}
            table[lab] = {'dims': recs[0]['dims'], 'aux_val': av, 'target': tg}
            lines.append(f"| {lab} | {recs[0]['dims']} | {av[0]:.3f} | " + ' | '.join(
                f'{tg[b][0]:.3f} ({tg[b][1]:.3f})' for b in BUD) + ' |')
        lines += ['', 'Paired differences (full residual bank − comparator; for "wide (selected)", '
                  'the residual bank cut by aux-label stopping − wide), target R²:', '',
                  '| cell | comparator | ' + ' | '.join(f'@{b}' for b in BUD) + ' |',
                  '|---|---|' + '---|' * len(BUD)]
        diffs = {}
        for key in rs[0]['cells']:
            for comp in ('independent', 'wide', 'residual_from_anchor', 'wide (selected)'):
                d = {}
                for b in BUD:
                    vals = []
                    for r in rs:
                        c = r['cells'][key]
                        a = c['residual'][-1]['target'][b]
                        if comp == 'wide (selected)':
                            a = selected(c['residual'])['target'][b]
                            vals.append(a - c['wide']['target'][b])
                            continue
                        o = c['wide']['target'][b] if comp == 'wide' else c[comp][-1]['target'][b]
                        vals.append(a - o)
                    d[b] = _mean_se(vals)
                diffs[f'{key} vs {comp}'] = d
                lines.append(f'| {key} | {comp} | ' + ' | '.join(
                    f'{d[b][0]:+.3f} ({d[b][1]:.3f})' for b in BUD) + ' |')
        lines.append('')
        summary[f'{world}_aux{n_aux}_rows{rows_}'] = {'table': table, 'diffs': diffs, 'seeds': len(rs)}
    lines += crossfit_lines(runs, summary)
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def crossfit_lines(runs, summary):
    """Tables for member-level cross-fitted residual banks, paired with the main runs' wide adapter."""
    cf = {}
    for f in sorted(glob.glob(os.path.join(OUT, 'crossfit', '*.json'))):
        r = json.load(open(f))
        cf.setdefault((r['world'], r['n_aux']), []).append(r)
    lines = []
    for (world, n_aux), rs in sorted(cf.items()):
        main_runs = {r['seed']: r for r in runs.get((world, n_aux, 4000), [])}
        lines += [f'## Cross-fitted residual banks: {world} world, {n_aux} aux tasks '
                  f'({len(rs)} seeds)', '',
                  '| cell | members | fit target var | aux val R² | ' +
                  ' | '.join(f'@{b}' for b in BUD) + ' | − wide @16 | − wide @64 |',
                  '|---|---|---|---|' + '---|' * (len(BUD) + 2)]
        for key in rs[0]['cells']:
            for k in range(len(rs[0]['cells'][key])):
                st = [r['cells'][key][k] for r in rs]
                tg = {b: _mean_se([q['target'][b] for q in st]) for b in BUD}
                dw = {b: _mean_se([r['cells'][key][k]['target'][b]
                                   - main_runs[r['seed']]['cells'][key]['wide']['target'][b]
                                   for r in rs if r['seed'] in main_runs]) for b in ('16', '64')}
                lines.append(f'| {key} | {k + 1} | {np.mean([q["fit_target_var"] for q in st]):.3f}'
                             f' | {np.mean([q["aux_val_r2"] for q in st]):.3f} | ' +
                             ' | '.join(f'{tg[b][0]:.3f}' for b in BUD) +
                             f' | {dw["16"][0]:+.3f} ({dw["16"][1]:.3f})'
                             f' | {dw["64"][0]:+.3f} ({dw["64"][1]:.3f}) |')
                summary.setdefault('crossfit', {})[f'{world}_aux{n_aux}_{key}_{k + 1}'] = {
                    'target': tg, 'minus_wide': dw}
        lines.append('')
    return lines


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['nets', 'run', 'crossfit', 'analyze'])
    p.add_argument('--world', default='centre', choices=sorted(lr.WORLDS))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--aux', type=int, default=6)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--aux-rows', type=int, default=4000)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    if a.stage == 'nets':
        stage_nets(a.world, a.seed)
    elif a.stage == 'crossfit':
        stage_crossfit(a.world, a.seed, a.aux)
    elif a.stage == 'run':
        stage_run(a.world, a.seed, a.aux, a.quick, a.aux_rows)
    else:
        stage_analyze()


if __name__ == '__main__':
    main()
