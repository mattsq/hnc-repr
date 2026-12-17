"""R7 T1 and T4 driver: a learned task-covariance prior for frozen few-shot probes.

Stages (anchors in the git-ignored runs/r6_latent_reuse, numbers in
results/r7_task_prior):

    python -m hnc_repr.experiments.task_prior nets   --world centre --seed 0
    python -m hnc_repr.experiments.task_prior run    --world centre --seed 0
    python -m hnc_repr.experiments.task_prior relate --seed 0
    python -m hnc_repr.experiments.task_prior analyze

``nets`` pretrains only the R6 anchor (same recipe and path as
``latent_reuse nets``). ``run`` (T1) evaluates, on the anchor's frozen
layers, ridge, PCA + ridge, the task prior built from 6 / 24 / 96 auxiliary
tasks (base kernel standardised or whitened), auxiliary predictions alone, the
frozen bottleneck and adapter, and a tuned fine-tuning control (augmented
Lagrangian or distillation at <= 1% relative source drift, kappa 10), all
under the same probe. ``relate`` (T4) builds 24-task auxiliary banks whose
latent sets share 4, 3, 2, 1 or 0 of the 4 target latents (the rest from the
source latents), plus pure-noise and oracle (target-function) banks, and
evaluates the prior on each.

Probe: kernel ridge, penalty and candidate kernel (prior weight alpha, number
of PCs) chosen per target task by exact leave-one-out on the labelled rows.
Label subsets are drawn exactly as in ``reuse_world.ridge_probe_scores``
(20 resplits, RNG 90000 + seed), so they match R6.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from .. import adaptation as ad
from .. import task_prior as tp
from ..reuse_world import LATENTS, RELATED, _apply, _task_bank, features, output_scales, \
    train_regressor
from .latent_reuse import PRETRAIN_STEPS, WORLDS, _aux_readout, compact, load_world, net_path

OUT = 'results/r7_task_prior'
BUDGETS = (16, 32, 64, 128)
RESPLITS = 20
PCS = (2, 4, 8, 16, 32, 64, 128, 256)
SOURCE_SET = (0, 1, 2, 3)
TARGET_SET = (4, 5, 6, 7)  # target latents of the centre world


def stage_nets(world, seed, rep=16):
    path = net_path(world, seed, rep, 'anchor')
    if os.path.exists(path):
        return
    w, s = load_world(world, seed)
    p = s['pretrain']
    model, info = train_regressor(w['x'][p], w['source'][p], rep=rep, steps=PRETRAIN_STEPS,
                                  seed=seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'model': model, 'info': info}, path)
    print(world, seed, rep, 'anchor', info, flush=True)


def make_bank(w, s, latents, count, seed, tag):
    """``count`` random tanh tasks of the given latent set, standardised on the aux rows."""
    weights = np.zeros(LATENTS)
    weights[list(latents)] = 1.0
    rng = np.random.default_rng([710_000, seed, tag])
    y = _apply(_task_bank(rng, count, weights), w['u'])
    a = y[s['aux']]
    return (y - a.mean(0)) / a.std(0)


def label_draws(seed, pool_size):
    """Labelled pool subsets per budget, drawn as in ``ridge_probe_scores``."""
    rng = np.random.default_rng(90_000 + seed)
    draws = {b: [rng.choice(pool_size, size=b, replace=False) for _ in range(RESPLITS)]
             for b in BUDGETS}
    draws['full'] = [np.arange(pool_size)]
    return draws


def finetune_control(anchor, w, s, kappa=10.0, threshold=1e-2, seed=0):
    """R6's best fine-tuning control: augmented Lagrangian or distillation at <= 1% drift.

    Candidates every 100 steps; selected by aux validation readout among those
    with relative source drift <= ``threshold`` on the aux validation rows.
    """
    from ..latent_factors import flat
    x = w['x']
    scales = output_scales(kappa, w['source'].shape[1])
    theta0, run = flat(anchor)
    xa, xv = x[s['aux']], x[s['aux_val']]
    with torch.no_grad():
        ref = run(theta0, xv)[0]
    best, start = None, time.perf_counter()
    runs = [dict(eps=threshold), dict(lam=100.0), dict(lam=1000.0)]
    for cfg in runs:
        for theta, m in ad.finetune(anchor, xa, w['aux'][s['aux']], scales, lr=3e-4, seed=seed,
                                    **cfg):
            if m['step'] == 0:
                continue
            with torch.no_grad():
                drift = ad.relative_drift(run(theta, xv)[0], ref, scales)
                if drift > threshold:
                    continue
                z = run(theta, x)[1].numpy()
            score = _aux_readout(z, w, s)
            if best is None or score > best[0]:
                best = (score, z, {**{k: m.get(k) for k in ('method', 'lam', 'eps', 'step')},
                                   'drift_val': drift, 'aux_val': score})
    return best[1], {**best[2], 'seconds': time.perf_counter() - start}


class Evaluator:
    """Evaluate methods (lists of candidate kernels built from views) on shared label draws."""

    def __init__(self, w, s, seed):
        self.y_pool = w['target'][s['pool']]
        self.y_test = w['target'][s['test']]
        self.pool, self.test = s['pool'], s['test']
        self.draws = label_draws(seed, len(self.pool))
        self.views = {}

    def add_view(self, name, f):
        self.views[name] = tp.as_view(f)

    def run(self, methods):
        """``methods``: name -> list of candidates; a candidate is ``(view, None)`` or
        ``(base view, aux view, alpha)``. Returns, per selection mode, method and
        budget, the mean R2, per-task means and the frequency of each selected
        candidate."""
        order = list(methods)
        last = {}  # view -> index of the last method that uses it (grams freed after)
        for i, m in enumerate(order):
            for c in methods[m]:
                for v in c[:2]:
                    if v:
                        last[v] = i
        res = {mode: {m: {} for m in methods} for mode in tp.MODES}
        for budget, draws in self.draws.items():
            acc = {(mode, m): [] for mode in tp.MODES for m in methods}
            picks = {(mode, m): np.zeros(len(c)) for mode in tp.MODES
                     for m, c in methods.items()}
            for idx in draws:
                lab, test = self.pool[idx], self.test
                grams = {}
                y = self.y_pool[idx]
                for i, (m, cands) in enumerate(methods.items()):
                    for c in cands:
                        for v in c[:2]:
                            if v and v not in grams:
                                grams[v] = tp.gram(self.views[v], lab, test)
                    ks = [_lazy(grams, c) for c in cands]
                    sel = tp.select_predict(ks, y, modes=tp.MODES)
                    for mode, (pred, ci, _) in sel.items():
                        acc[mode, m].append(tp.r2_columns(pred, self.y_test))
                        np.add.at(picks[mode, m], ci, 1)
                    for v in [v for v in grams if last[v] == i]:
                        del grams[v]
            for (mode, m), vals in acc.items():
                per = np.mean(vals, axis=0)
                pk = picks[mode, m]
                res[mode][m][str(budget)] = {'r2': float(per.mean()), 'per_task': per.tolist(),
                                             'picks': (pk / pk.sum()).tolist()}
            print(budget, {m: round(res['task'][m][str(budget)]['r2'], 3) for m in methods},
                  flush=True)
        return res


def _lazy(grams, c):
    """Candidate kernel: labelled block now, test block built only if selected."""
    if len(c) == 2 or c[1] is None:
        return grams[c[0]]
    b, a, alpha = grams[c[0]], grams[c[1]], c[2]
    return ((1 - alpha) * b[0] + alpha * a[0], lambda: (1 - alpha) * b[1] + alpha * a[1])


def prior(base, aux):
    return [(base, aux, a) for a in tp.ALPHAS]


def _anchor_features(world, seed, w, rep=16):
    anchor = torch.load(net_path(world, seed, rep, 'anchor'), weights_only=False)['model']
    o, z, taps = features(anchor, w['x'])
    return anchor, o, z, np.concatenate(taps + [z], 1)


def stage_run(world, seed, rep=16, quick=False):
    torch.set_num_threads(1)
    w, s = compact(*load_world(world, seed))
    anchor, o, z, h = _anchor_features(world, seed, w, rep)
    ev = Evaluator(w, s, seed)
    info = {'world': world, 'seed': seed, 'rep': rep,
            'source_test_r2': float(tp.r2_columns(o[s['test']], w['source'][s['test']]).mean())}
    hs = tp.standardise(h)
    ev.add_view('layers', hs)
    ev.add_view('white', tp.whiten(h))
    info['white_dims'] = int(ev.views['white'].shape[1])
    ev.add_view('emb', tp.standardise(z))
    ev.add_view('raw', w['x'].numpy())
    pcs = tp.principal_components(h, k=max(PCS))
    for k in PCS:
        ev.add_view(f'pc{k}', pcs[:, :k])
    aux_set = RELATED[w['config']['relatedness']][0]
    banks = {'aux6': w['aux'][s['aux']]}
    for count in (24, 96):
        banks[f'aux{count}'] = make_bank(w, s, aux_set, count, seed, count)[s['aux']]
    info['aux_loo_r2'] = {}
    for name, y in banks.items():
        pred, _, r2 = tp.aux_readouts(h, y, s['aux'])
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = float(np.mean(r2))
    pred, _, r2 = tp.aux_readouts(w['x'].numpy(), banks['aux6'], s['aux'])
    ev.add_view('P_raw_aux6', pred)
    info['aux_loo_r2']['raw_aux6'] = float(np.mean(r2))
    for name, hidden in (('bottleneck', 0), ('adapter', 256)):
        adp, _ = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], rep, hidden=hidden, seed=seed)
        ev.add_view(name, ad.embed(adp, h))
    if not quick:
        zft, info['finetune'] = finetune_control(anchor, w, s, seed=seed)
        ev.add_view('finetune', zft)
    methods = {
        'ridge_layers': [('layers', None)], 'ridge_white': [('white', None)],
        'ridge_emb': [('emb', None)], 'ridge_raw': [('raw', None)],
        'pca_layers': [(f'pc{k}', None) for k in PCS],
        'bottleneck': [('bottleneck', None)], 'adapter': [('adapter', None)],
        'prior_bottleneck': prior('layers', 'bottleneck'),
        'prior_raw_aux6': prior('raw', 'P_raw_aux6'),
    }
    if not quick:
        methods['finetune'] = [('finetune', None)]
    for name in banks:
        methods[f'auxpred_{name}'] = [(f'P_{name}', None)]
        methods[f'prior_{name}'] = prior('layers', f'P_{name}')
        methods[f'prior_white_{name}'] = prior('white', f'P_{name}')
    for a in tp.ALPHAS:  # fixed-alpha diagnostics (penalty still by LOO)
        methods[f'fixed_aux24_a{a:g}'] = [('layers', f'P_aux24', a)]
    if quick:
        ev.draws = {k: v[:2] for k, v in ev.draws.items() if k != 'full'}
    start = time.perf_counter()
    res = ev.run(methods)
    info['probe_seconds'] = time.perf_counter() - start
    _save('run', world, seed, {'info': info, 'modes': res,
                               'candidates': {m: [list(map(str, c)) for c in cands]
                                              for m, cands in methods.items()}})


RELATE_BANKS = {f'overlap{k}': TARGET_SET[:k] + SOURCE_SET[:4 - k] for k in (4, 3, 2, 1, 0)}


def stage_relate(seed, rep=16, count=24):
    torch.set_num_threads(1)
    world = 'centre'
    w, s = compact(*load_world(world, seed))
    _, _, _, h = _anchor_features(world, seed, w, rep)
    ev = Evaluator(w, s, seed)
    ev.add_view('layers', tp.standardise(h))
    info = {'world': world, 'seed': seed, 'count': count, 'aux_loo_r2': {},
            'latents': {k: list(v) for k, v in RELATE_BANKS.items()}}
    banks = {k: make_bank(w, s, v, count, seed, 100 + i)[s['aux']]
             for i, (k, v) in enumerate(RELATE_BANKS.items())}
    banks['noise'] = np.random.default_rng([720_000, seed]).normal(size=(len(s['aux']), count))
    banks['oracle'] = w['target'][s['aux']]
    methods = {'ridge_layers': [('layers', None)]}
    for name, y in banks.items():
        pred, _, r2 = tp.aux_readouts(h, y, s['aux'])
        ev.add_view(f'P_{name}', pred)
        info['aux_loo_r2'][name] = float(np.mean(r2))
        methods[f'prior_{name}'] = prior('layers', f'P_{name}')
        methods[f'auxpred_{name}'] = [(f'P_{name}', None)]
    res = ev.run(methods)
    _save('relate', world, seed, {'info': info, 'modes': res})


def _save(stage, world, seed, obj):
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    with open(os.path.join(OUT, 'raw', f'{stage}_{world}_s{seed}.json'), 'w') as fh:
        json.dump(obj, fh)


# ------------------------------------------------------------------ analysis

KEYS = [str(b) for b in BUDGETS] + ['full']


def _mean_table(runs, methods, title, ref='ridge_layers'):
    lines = [f'### {title}', '', '| method | ' + ' | '.join(KEYS) + f' | vs {ref} @16 | '
             f'vs {ref} @64 |', '|---' * (len(KEYS) + 3) + '|']
    for m in methods:
        if any(m not in r['methods'] for r in runs):
            continue
        vals = [np.mean([r['methods'][m][k]['r2'] for r in runs]) for k in KEYS]
        diffs = []
        for b in ('16', '64'):
            d = np.array([r['methods'][m][b]['r2'] - r['methods'][ref][b]['r2'] for r in runs])
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
            diffs.append(f'{d.mean():+.3f} ({se:.3f})')
        lines.append(f'| {m} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' | '
                     + ' | '.join(diffs) + ' |')
    return lines + ['']


def _alpha_line(runs, m):
    """Mean selected alpha per budget for a prior method."""
    out = []
    for k in KEYS:
        a = np.mean([np.dot(r['methods'][m][k]['picks'], tp.ALPHAS) for r in runs])
        out.append(f'{a:.2f}')
    return out


EVIDENCE_METHODS = ('ridge_layers', 'bottleneck', 'prior_aux6', 'prior_aux24', 'prior_white_aux24',
                    'auxpred_aux24', 'prior_overlap4', 'prior_overlap2', 'prior_overlap0',
                    'prior_noise')
MODE_TITLES = {'task': 'per-task LOO selection (main protocol)',
               'joint': 'LOO averaged over the 8 target tasks (shared choice, as R6 RidgeCV)',
               'evidence': 'marginal-likelihood selection (empirical Bayes)'}


def _with_mode(runs, mode):
    return [{**r, 'methods': r['modes'][mode]} for r in runs]


def stage_analyze():
    lines = ['# R7 T1/T4 tables (generated by `task_prior analyze`)', '',
             'Target R2 on the 5,000 test rows, mean over the 8 target tasks, 20 label '
             'resplits and seeds. Differences are paired over seeds: mean (standard error).', '']
    summary = {}
    for stage in ('run', 'relate'):
        files = sorted(glob.glob(os.path.join(OUT, 'raw', f'{stage}_*.json')))
        by_world = {}
        for f in files:
            r = json.load(open(f))
            by_world.setdefault(r['info']['world'], []).append(r)
        for world, runs in by_world.items():
            ms = list(runs[0]['modes']['task'])
            summary[f'{stage}_{world}'] = {
                mode: {m: {k: float(np.mean([r['modes'][mode][m][k]['r2'] for r in runs]))
                           for k in KEYS} for m in ms} for mode in tp.MODES}
            lines += [f'## {stage} / {world} ({len(runs)} seeds)', '']
            main = [m for m in ms if not m.startswith('fixed_')]
            for mode in tp.MODES:
                rm = _with_mode(runs, mode)
                pick = main if mode != 'evidence' else [m for m in main if m in EVIDENCE_METHODS]
                lines += _mean_table(rm, pick, f'Selection: {MODE_TITLES[mode]}')
            if stage == 'run':
                lines += _mean_table(_with_mode(runs, 'task'),
                                     [m for m in ms if m.startswith('fixed_')],
                                     'Fixed prior weight alpha, aux24 bank (penalty by per-task LOO)')
            lines += ['Aux readout LOO R2 on the aux rows: ' + ', '.join(
                f"{k} {np.mean([r['info']['aux_loo_r2'][k] for r in runs]):.2f}"
                for k in runs[0]['info']['aux_loo_r2']), '']
            if 'finetune' in runs[0]['info']:
                lines += ['Fine-tuning control selected: ' + '; '.join(
                    f"seed {r['info']['seed']}: {r['info']['finetune']['method']} "
                    f"step {r['info']['finetune']['step']}, drift "
                    f"{r['info']['finetune']['drift_val']:.1e}" for r in runs), '']
            priors = [m for m in ms if m.startswith('prior')]
            for mode in ('task', 'joint'):
                rm = _with_mode(runs, mode)
                lines += [f'### Mean selected alpha ({mode})', '',
                          '| method | ' + ' | '.join(KEYS) + ' |', '|---' * (len(KEYS) + 1) + '|']
                lines += [f'| {m} | ' + ' | '.join(_alpha_line(rm, m)) + ' |' for m in priors]
                lines.append('')
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('nets', 'run', 'relate', 'analyze'))
    ap.add_argument('--world', default='centre', choices=tuple(WORLDS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    if a.stage == 'nets':
        stage_nets(a.world, a.seed)
    elif a.stage == 'run':
        stage_run(a.world, a.seed, quick=a.quick)
    elif a.stage == 'relate':
        stage_relate(a.seed)
    else:
        stage_analyze()


if __name__ == '__main__':
    main()
