"""R7 T5 driver: task-covariance probe priors from label-free pseudo-tasks.

    python -m hnc_repr.experiments.pseudo_prior run --world centre --seed 0
    python -m hnc_repr.experiments.pseudo_prior analyze

Anchors are R6's (``task_prior nets`` or ``latent_reuse nets`` trains them into
the git-ignored runs/r6_latent_reuse). Everything is evaluated with T1's
probe (``task_prior.Evaluator``: kernel ridge, prior weight alpha and penalty
chosen on the labelled rows by per-task LOO, LOO shared across target tasks,
or marginal likelihood; R6 label draws).

Pseudo-task readouts are fitted on the inputs of the 4,000 aux rows only;
no auxiliary or target label is used by any ``pseudo_*`` method. The
supervised T1 priors (6 and 24 aux tasks) and the oracle prior (target
functions on the aux rows) are re-run as references.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from .. import pseudo_tasks as pt
from .. import task_prior as tp
from ..reuse_world import RELATED
from .latent_reuse import WORLDS, compact, load_world
from .task_prior import KEYS, MODE_TITLES, Evaluator, _anchor_features, _with_mode, make_bank, \
    prior

OUT = 'results/r7_pseudo_prior'
POWERS = (0.0, 0.5, 1.0, 2.0, 4.0)
RESIDUAL_BANKS = ('xcol128', 'xfn96', 'hfn96', 'mask96', 'mask24', 'pooled')


def pseudo_banks(w, s, anchor, o, z, h, seed, quick=False):
    """Label-free pseudo-task targets (all rows x tasks) and masked-column predictions.

    Returns ``(targets, predictions, info)``: ``targets`` maps a bank name to
    pseudo-targets whose readouts are then fitted on the aux rows;
    ``predictions`` maps a bank name to readout predictions already computed
    (masked-column prediction fits its own readouts).
    """
    x = w['x'].numpy()
    A = s['aux']
    targets = {
        'src': pt.source_outputs(o, A),
        'xcol24': pt.input_columns(x, 24, seed, A),
        'xcol128': pt.input_columns(x, 128, seed, A),
        'xpc24': pt.input_pcs(x, 24, A),
        'xfn24': pt.random_functions(x, 24, seed, A, tag=1),
        'xfn96': pt.random_functions(x, 96, seed, A, tag=1),
        'hfn24': pt.random_functions(h, 24, seed, A, tag=2),
        'hfn96': pt.random_functions(h, 96, seed, A, tag=2),
        'zfn24': pt.random_functions(z, 24, seed, A, tag=3),
        'hclus8': pt.cluster_indicators(h, 8, seed, A),
        'hclus32': pt.cluster_indicators(h, 32, seed, A),
        'xclus32': pt.cluster_indicators(x, 32, seed, A),
    }
    preds, info = {}, {}
    cols = np.random.default_rng([750_000, seed]).permutation(x.shape[1])
    counts = (24,) if quick else (24, 96)
    for count in counts:
        start = time.perf_counter()
        p, r2 = pt.masked_column_readouts(anchor, x, cols[:count], A, h=h)
        preds[f'mask{count}'] = p
        info[f'mask{count}'] = {'loo_r2': float(r2.mean()),
                                'seconds': time.perf_counter() - start}
    return targets, preds, info


def stage_run(world, seed, rep=16, quick=False):
    torch.set_num_threads(1)
    w, s = compact(*load_world(world, seed))
    anchor, o, z, h = _anchor_features(world, seed, w, rep)
    ev = Evaluator(w, s, seed)
    info = {'world': world, 'seed': seed, 'rep': rep,
            'source_test_r2': float(tp.r2_columns(o[s['test']], w['source'][s['test']]).mean()),
            'aux_loo_r2': {}}
    ev.add_view('layers', tp.standardise(h))
    pcs = tp.principal_components(h, k=256)
    for k in (2, 4, 8, 16, 32, 64, 128, 256):
        ev.add_view(f'pc{k}', pcs[:, :k])
    for p in POWERS:
        ev.add_view(f'spec{p:g}', pt.spectral_view(h, p))
    from .. import adaptation as ad
    adp, _ = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], rep, hidden=0, seed=seed)
    ev.add_view('bottleneck', ad.embed(adp, h))

    # Supervised references (T1) and the oracle prior.
    aux_set = RELATED[w['config']['relatedness']][0]
    sup = {'aux6': w['aux'][s['aux']],
           'aux24': make_bank(w, s, aux_set, 24, seed, 24)[s['aux']],
           'oracle': w['target'][s['aux']]}
    for name, y in sup.items():
        pred, _, r2 = tp.aux_readouts(h, y, s['aux'])
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = float(np.mean(r2))

    start = time.perf_counter()
    targets, preds, info['masked'] = pseudo_banks(w, s, anchor, o, z, h, seed, quick)
    for name, y in targets.items():
        pred, _, r2 = tp.aux_readouts(h, y[s['aux']], s['aux'])
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = float(np.mean(r2))
    for name, pred in preds.items():
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = info['masked'][name]['loo_r2']
    pseudo = list(targets) + list(preds)
    # A pooled pseudo prior: all pseudo readout predictions together, each bank
    # weighted equally (concatenating unit-norm views averages their kernels).
    pooled = np.concatenate([ev.views[f'P_{b}'] / np.sqrt(len(pseudo)) for b in pseudo], 1)
    ev.views['P_pooled'] = pooled
    pseudo_all = pseudo + ['pooled']
    # Residualised variants: pseudo-task predictions with the part linear in the
    # anchor's embedding removed (fitted on the aux rows' inputs).
    for name in RESIDUAL_BANKS:
        if f'P_{name}' in ev.views:
            ev.add_view(f'P_res_{name}', pt.residualise(ev.views[f'P_{name}'], z, s['aux']))
            pseudo_all.append(f'res_{name}')
    ev.add_view('layers_resz', pt.residualise(tp.standardise(h), z, s['aux']))
    info['pseudo_seconds'] = time.perf_counter() - start

    methods = {
        'ridge_layers': [('layers', None)],
        'pca_layers': [(f'pc{k}', None) for k in (2, 4, 8, 16, 32, 64, 128, 256)],
        'spectral': [(f'spec{p:g}', None) for p in POWERS],
        'bottleneck': [('bottleneck', None)],
        'ridge_layers_resz': [('layers_resz', None)],
    }
    for name in sup:
        methods[f'prior_{name}'] = prior('layers', f'P_{name}')
    methods['auxpred_aux24'] = [('P_aux24', None)]
    for name in pseudo_all:
        methods[f'pseudo_{name}'] = prior('layers', f'P_{name}')
        methods[f'pseudopred_{name}'] = [(f'P_{name}', None)]
    # Choose the pseudo bank as well as alpha from the labelled rows.
    methods['pseudo_select'] = [c for b in pseudo_all for c in prior('layers', f'P_{b}')]
    if quick:
        ev.draws = {k: v[:2] for k, v in ev.draws.items() if k != 'full'}
    start = time.perf_counter()
    res = ev.run(methods)
    info['probe_seconds'] = time.perf_counter() - start
    info['banks'] = pseudo_all
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    with open(os.path.join(OUT, 'raw', f'run_{world}_s{seed}.json'), 'w') as fh:
        json.dump({'info': info, 'modes': res,
                   'candidates': {m: [list(map(str, c)) for c in cands]
                                  for m, cands in methods.items()}}, fh)


def stage_factors(world, seed, rep=16):
    """Ceiling for label-free pseudo-tasks: random tasks of all 8 true latents.

    A perfect unsupervised method could at best recover the world's factors
    without knowing which of them the target tasks use. These banks use the
    latents themselves (no labels) on all 8 factors, or on the 4 source
    factors plus the 4 target factors split as in T4, to bound what any
    label-free pseudo-task family can give.
    """
    torch.set_num_threads(1)
    w, s = compact(*load_world(world, seed))
    _, _, _, h = _anchor_features(world, seed, w, rep)
    ev = Evaluator(w, s, seed)
    ev.add_view('layers', tp.standardise(h))
    info = {'world': world, 'seed': seed, 'aux_loo_r2': {}}
    banks = {'factors8_24': (tuple(range(8)), 24), 'factors8_96': (tuple(range(8)), 96),
             'target4_24': (RELATED[w['config']['relatedness']][1], 24)}
    methods = {'ridge_layers': [('layers', None)]}
    for i, (name, (lat, count)) in enumerate(banks.items()):
        y = make_bank(w, s, lat, count, seed, 200 + i)[s['aux']]
        pred, _, r2 = tp.aux_readouts(h, y, s['aux'])
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = float(np.mean(r2))
        methods[f'prior_{name}'] = prior('layers', f'P_{name}')
        methods[f'auxpred_{name}'] = [(f'P_{name}', None)]
    res = ev.run(methods)
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    with open(os.path.join(OUT, 'raw', f'factors_{world}_s{seed}.json'), 'w') as fh:
        json.dump({'info': info, 'modes': res}, fh)


# ------------------------------------------------------------------ analysis

def _table(runs, methods, ref='ridge_layers'):
    lines = ['| method | ' + ' | '.join(KEYS) + f' | vs {ref} @16 | vs {ref} @64 |',
             '|---' * (len(KEYS) + 3) + '|']
    for m in methods:
        vals = [np.mean([r['methods'][m][k]['r2'] for r in runs]) for k in KEYS]
        diffs = []
        for b in ('16', '64'):
            d = np.array([r['methods'][m][b]['r2'] - r['methods'][ref][b]['r2'] for r in runs])
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
            diffs.append(f'{d.mean():+.3f} ({se:.3f})')
        lines.append(f'| {m} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' | '
                     + ' | '.join(diffs) + ' |')
    return lines + ['']


def _alpha(runs, m, k):
    return np.mean([np.dot(r['methods'][m][k]['picks'], tp.ALPHAS) for r in runs])


def stage_analyze():
    files = sorted(glob.glob(os.path.join(OUT, 'raw', 'run_*.json')))
    by_world = {}
    for f in files:
        r = json.load(open(f))
        by_world.setdefault(r['info']['world'], []).append(r)
    lines = ['# R7 T5 tables (generated by `pseudo_prior analyze`)', '',
             'Target R2 on the 5,000 test rows, mean over the 8 target tasks, 20 label resplits '
             'and seeds. Differences are paired over seeds: mean (standard error).', '']
    summary = {}
    for world, runs in by_world.items():
        ms = list(runs[0]['modes']['task'])
        banks = runs[0]['info']['banks']
        summary[world] = {mode: {m: {k: float(np.mean([r['modes'][mode][m][k]['r2']
                                                        for r in runs])) for k in KEYS}
                                 for m in ms} for mode in tp.MODES}
        lines += [f'## {world} ({len(runs)} seeds)', '']
        for mode in ('joint', 'task', 'evidence'):
            rm = _with_mode(runs, mode)
            main = [m for m in ms if not m.startswith('pseudopred_')]
            lines += [f'### Selection: {MODE_TITLES[mode]}', ''] + _table(rm, main)
        rm = _with_mode(runs, 'joint')
        lines += ['### Pseudo-task readout predictions alone (shared selection)', '',
                  'The full-label column is a relatedness index: how much of the targets the '
                  'pseudo-task predictions can express.', '']
        lines += _table(rm, [f'pseudopred_{b}' for b in banks] + ['auxpred_aux24'])
        lines += ['### Mean selected alpha (shared selection)', '',
                  '| method | ' + ' | '.join(KEYS) + ' |', '|---' * (len(KEYS) + 1) + '|']
        for m in [m for m in ms if m.startswith('prior_') or
                  (m.startswith('pseudo_') and m != 'pseudo_select')]:
            lines.append(f'| {m} | ' + ' | '.join(f'{_alpha(rm, m, k):.2f}' for k in KEYS) + ' |')
        lines.append('')
        sel = runs[0]['candidates']['pseudo_select']
        lines += ['### Banks chosen by `pseudo_select` (shared selection, share of choices)', '',
                  '| budget | ' + ' | '.join(banks) + ' |', '|---' * (len(banks) + 1) + '|']
        for k in KEYS:
            pk = np.mean([r['methods']['pseudo_select'][k]['picks'] for r in rm], axis=0)
            per_bank = [pk[i * len(tp.ALPHAS):(i + 1) * len(tp.ALPHAS)].sum()
                        for i in range(len(banks))]
            lines.append(f'| {k} | ' + ' | '.join(f'{v:.2f}' for v in per_bank) + ' |')
        lines.append('')
        assert len(sel) == len(banks) * len(tp.ALPHAS)
        lines += ['Readout LOO R2 of each bank on the aux rows: ' + ', '.join(
            f"{k} {np.mean([r['info']['aux_loo_r2'][k] for r in runs]):.2f}"
            for k in runs[0]['info']['aux_loo_r2']), '']
        lines += ['Cost per seed: pseudo-task construction ' + ', '.join(
            f"{r['info']['pseudo_seconds']:.0f} s" for r in runs) + '; probe grid ' + ', '.join(
            f"{r['info']['probe_seconds']:.0f} s" for r in runs) + '.', '']
    fac = sorted(glob.glob(os.path.join(OUT, 'raw', 'factors_*.json')))
    by_world = {}
    for f in fac:
        r = json.load(open(f))
        by_world.setdefault(r['info']['world'], []).append(r)
    for world, runs in by_world.items():
        ms = list(runs[0]['modes']['task'])
        summary[f'factors_{world}'] = {
            mode: {m: {k: float(np.mean([r['modes'][mode][m][k]['r2'] for r in runs]))
                       for k in KEYS} for m in ms} for mode in tp.MODES}
        lines += [f'## Factor ceiling / {world} ({len(runs)} seeds)', '',
                  'Random tasks of the true latents (no labels): all 8 factors, or the 4 target '
                  'factors (= T1 aux24 bank with a fresh RNG).', '']
        for mode in ('joint', 'task'):
            lines += [f'### Selection: {MODE_TITLES[mode]}', ''] + _table(_with_mode(runs, mode), ms)
        rm = _with_mode(runs, 'joint')
        lines += ['Mean selected alpha (shared): ' + '; '.join(
            f"{m} " + ' / '.join(f'{_alpha(rm, m, k):.2f}' for k in KEYS)
            for m in ms if m.startswith('prior_')), '']
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('run', 'factors', 'analyze'))
    ap.add_argument('--world', default='centre', choices=tuple(WORLDS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    if a.stage == 'run':
        stage_run(a.world, a.seed, quick=a.quick)
    elif a.stage == 'factors':
        stage_factors(a.world, a.seed)
    else:
        stage_analyze()


if __name__ == '__main__':
    main()
