"""Anchor discard test: does the anchor throw away label-relevant information?

Round 4 closed with the same pattern three times: whatever HNC steering
recovers, concatenating the raw columns or the anchor's own first layer to the
anchor recovers as much or more, for free (PR #21). Before any further
label-free walk, this experiment asks the prior question directly. For each
anchor and table it compares probes on

* ``A``          the anchor's final representation (what a walk preserves),
* ``A+raw``      the anchor plus the raw (encoded) columns,
* ``A+first``    the anchor plus its own first nonlinear layer,
* ``A+rand``     the anchor plus an untrained encoder's last tap (a control for
                 "more features" rather than discarded information),

and, for reference, ``raw``, ``first``, ``all`` (every tap of the anchor) and
``rand`` alone. A positive ``A+raw - A`` or ``A+first - A`` that ``A+rand - A``
does not match is information the anchor discards and HNC steering could in
principle recover; zero means there is nothing for a label-free walk to find
in the inputs of that anchor.

Anchors (per table and seed, rebuilt here because weights are not in git):

* ``vime_wide``  K3 stage 2 VIME anchor (4 residual blocks of width 256,
                 10k steps, lr 3e-4; R4 nonlinear probes),
* ``vicreg``     K3 VICReg anchor (same backbone, 32-d projector, lr 1e-3;
                 R4 label-free real-table check),
* ``small``      the round 1-2 encoder (``tabular.pretrain``: 64 wide, 16-d
                 embedding, 300 steps).

"First layer" is the first post-nonlinearity activation: tap 1 (stem plus
the first residual block) for the SSL encoders, GELU(first linear) for the
small encoder. Tables: K3's real tables plus ``synthetic``, and a positive
control in K2's latent-factor world (``k2world``), where the supervised source
anchor is known to discard s2, s3, s4 and s2*s3.

Probe families (all hyperparameters by nested CV on labelled rows only):

* ``linear``: protocol v2 tuned logistic / clipped tuned ridge for one block;
  for ``A+X`` the K5 weighted readout (anchor weight 1, extra-block weight
  tuned over 0..4, 0 = anchor alone).
* ``kernel``: RBF kernel ridge for one block; for ``A+X`` the anchor-centred
  additive kernel ``(K_A + w K_X) / (1 + w)`` with ``w`` tuned incl. 0.
* ``mlp``: one-hidden-layer MLP on the concatenation.

Label budgets 16, 64 and full (half the probe pool), on paired resplits.

    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.anchor_discards features --workers 4
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.anchor_discards probe --workers 4
    python -m hnc_repr.experiments.anchor_discards analyze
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

from ..evaluation import tuned_probe
from ..pretraining import PretrainConfig
from ..readouts import weighted_probe
from ..ssl_anchors import SSLConfig, effective_rank, pretrain_ssl
from ..tabular import pretrain as pretrain_small
from .h2_pareto import probe_splits
from .strong_anchor import ci95, load_task, tuned_ridge

OUT = Path('results/r5_anchor_discards')
FEATURES = Path('runs/r5_anchor_discards/features')        # git-ignored
TABLES = ('synthetic', 'adult', 'california-housing', 'digits', 'abalone', 'diamonds', 'k2world')
SEEDS = (0, 1, 2)
ANCHORS = ('vime_wide', 'vicreg', 'small')
K2_ANCHORS = ('k2_supervised', 'k2_vime')
K2_TASKS = ('s2', 's3', 's4', 's2s3')
K2_POOL = 1800                   # probe rows used from K2's 4000-row pool (matches the real tables)
SSL_RECIPES = {'vime_wide': ('vime', 3e-4), 'vicreg': ('vicreg', 1e-3)}
SSL_STEPS = 10000
EXTRA_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
BUDGETS = (16, 64, None)
REPEATS = {'linear': 10, 'kernel': 10, 'mlp': 5}
FAMILIES = ('linear', 'kernel', 'mlp')


def budget_name(b):
    return 'full' if b is None else f'l{b}'


# ------------------------------------------------------------------ features

@torch.no_grad()
def _ssl_features(model, x):
    z = model(x)[1]
    taps = [z[:, s].numpy().astype(np.float32) for s in model.tap_slices]
    return {'last': taps[-1], 'first': taps[0], 'all': np.concatenate(taps, axis=1)}


@torch.no_grad()
def _small_features(model, x):
    h1 = model.backbone[1](model.backbone[0](x))
    h2 = model.backbone[3](model.backbone[2](h1))
    z = model.backbone[4](h2)
    f = [t.numpy().astype(np.float32) for t in (h1, h2, z)]
    return {'last': f[2], 'first': f[0], 'all': np.concatenate(f, axis=1)}


@torch.no_grad()
def _tapnet_features(model, x):
    _, z, taps = model(x, return_taps=True)
    f = [t.numpy().astype(np.float32) for t in taps]
    return {'last': z.numpy().astype(np.float32), 'first': f[0], 'all': np.concatenate(f, axis=1)}


def _k2_data(seed):
    from .latent_factors import Seed
    s = Seed(seed, 'supervised')
    idx = s.splits['pool'][:K2_POOL]
    ys = {t: np.asarray(s.world['tasks'][t])[idx] for t in K2_TASKS}
    return s, s.x[idx], ys


def features_unit(args):
    table, seed, out_dir = args
    path = Path(out_dir) / f'{table}_s{seed}.npz'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    feats, meta = {}, dict(table=table, seed=seed, times={}, effective_rank={})
    if table == 'k2world':
        from ..latent_factors import TapNet, train_anchor
        from .latent_factors import ANCHOR_STEPS, ARCH
        s, x, ys = _k2_data(seed)
        for name in K2_ANCHORS:
            kind = 'supervised' if name == 'k2_supervised' else 'vime'
            y = s.source[s.splits['pretrain']] if kind == 'supervised' else None
            t0 = time.perf_counter()
            m, _ = train_anchor(s.pre, y, kind=kind, width=ARCH['width'], depth=ARCH['depth'],
                                rep=ARCH['rep'], steps=ANCHOR_STEPS,
                                seed=1000 * seed + (0 if kind == 'supervised' else 100))
            meta['times'][name] = time.perf_counter() - t0
            for k, v in _tapnet_features(m, x).items():
                feats[f'{name}__{k}'] = v
        torch.manual_seed(seed + 555)
        rnd = TapNet(x.shape[1], ARCH['width'], ARCH['depth'], ARCH['rep'] * 4, 'vime').eval()
        feats['rand'] = _tapnet_features(rnd, x)['last']
        for t, y in ys.items():
            feats[f'y__{t}'] = y
        meta['tasks'] = {t: ('classification' if t in ('s4',) else 'regression') for t in K2_TASKS}
    else:
        task = load_task(table, seed)
        parts, x = task['parts'], task['x']
        pool = x[parts[0]]
        idx = np.concatenate([parts[3], parts[4]])
        xp = x[idx]
        for name in ANCHORS:
            t0 = time.perf_counter()
            if name == 'small':
                m = pretrain_small(pool, 64, 16, 300, seed, 0.3)
                f = _small_features(m, xp)
            else:
                objective, lr = SSL_RECIPES[name]
                m, _ = pretrain_ssl(pool, SSLConfig(objective=objective),
                                    PretrainConfig(steps=SSL_STEPS, lr=lr, seed=seed))
                f = _ssl_features(m, xp)
            meta['times'][name] = time.perf_counter() - t0
            for k, v in f.items():
                feats[f'{name}__{k}'] = v
            print(f'features {table} s{seed} {name} {meta["times"][name]:.0f}s', flush=True)
        rnd, _ = pretrain_ssl(pool, SSLConfig(objective='random'), PretrainConfig(seed=seed + 555))
        feats['rand'] = _ssl_features(rnd, xp)['last']
        feats['y__target'] = np.asarray(task['y'])[idx]
        meta['tasks'] = {'target': task['task']}
        x = xp
    feats['raw'] = x.numpy().astype(np.float32)
    for k, v in feats.items():
        if not k.startswith('y__') and v.ndim == 2:
            meta['effective_rank'][k] = float(effective_rank(torch.as_tensor(v)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(f'features {table} s{seed} done', flush=True)
    return str(path)


# ------------------------------------------------------------------ probing

def nested_splits(y, classification, seed, repeats):
    """Paired 50/50 resplits with nested label subsets: {budget name: train rows}, test rows."""
    out = []
    if classification:
        small = probe_splits(y, seed, repeats, BUDGETS[0])
        big = probe_splits(y, seed, repeats, BUDGETS[1])
        for (tr, te, l16), (tr2, te2, l64) in zip(small, big, strict=True):
            assert np.array_equal(tr, tr2) and np.array_equal(te, te2)
            assert set(l16) <= set(l64)
            out.append(({'l16': l16, 'l64': l64, 'full': tr}, te))
        return out
    rng = np.random.default_rng(seed + 7919)
    n = len(y)
    for _ in range(repeats):
        p = rng.permutation(n)
        tr, te = p[:n // 2], p[n // 2:]
        lab = rng.permutation(tr)
        out.append(({'l16': lab[:16], 'l64': lab[:64], 'full': tr}, te))
    return out


def feature_sets(f, anchors, family=None):
    """name -> (blocks, kind); kind 'single' or 'pair' (anchor first).

    The MLP skips the all-taps sets (its slowest inputs; linear and kernel cover them).
    """
    sets = {'raw': ([f['raw']], 'single'), 'rand': ([f['rand']], 'single')}
    for a in anchors:
        last = f[f'{a}__last']
        sets[f'{a}'] = ([last], 'single')
        sets[f'{a}:first'] = ([f[f'{a}__first']], 'single')
        if family != 'mlp':
            sets[f'{a}:all'] = ([f[f'{a}__all']], 'single')
        sets[f'{a}+raw'] = ([last, f['raw']], 'pair')
        sets[f'{a}+first'] = ([last, f[f'{a}__first']], 'pair')
        sets[f'{a}+rand'] = ([last, f['rand']], 'pair')
    return sets


def probe_once(family, blocks, kind, tr, te, y, classification, seed, nl):
    a, b = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
    ytr, yte = y[tr], y[te]
    task = 'classification' if classification else 'regression'
    if family == 'linear':
        if kind == 'pair':
            r = weighted_probe(a, b, ytr, yte, modes=('standard', 'standard'),
                               grids=((1.0,), EXTRA_WEIGHTS), task=task, seed=seed)
            return r['accuracy' if classification else 'r2'], r['weights'][1]
        if classification:
            return tuned_probe(a, b, ytr, yte, seed=seed)['accuracy'], None
        return tuned_ridge(a, b, ytr, yte, clip=True)['r2'], None
    if family == 'kernel':
        if kind == 'pair':
            r = nl.anchor_kernel_probe(a, b, ytr, yte, classification=classification, seed=seed,
                                       weights=EXTRA_WEIGHTS)
            return r['score'], r['params']['member_weight']
        return nl.kernel_probe(a, b, ytr, yte, classification=classification, seed=seed)['score'], None
    r = nl.mlp_probe(a, b, ytr, yte, classification=classification, seed=seed)
    return r['score'], None


def probe_unit(args):
    table, seed, family, out = args
    path = Path(out) / 'raw' / f'{table}_s{seed}_{family}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    from .. import nonlinear_probes as nl
    fpath = FEATURES / f'{table}_s{seed}.npz'
    f = dict(np.load(fpath))
    meta = json.loads(fpath.with_suffix('.json').read_text())
    anchors = K2_ANCHORS if table == 'k2world' else ANCHORS
    sets = feature_sets(f, anchors, family)
    result = dict(table=table, seed=seed, family=family, tasks=meta['tasks'], scores={},
                  weights={}, seconds={})
    for tname, ttype in meta['tasks'].items():
        y = f[f'y__{tname}']
        classification = ttype == 'classification'
        splits = nested_splits(y, classification, seed, REPEATS[family])
        sc, wt, secs = {}, {}, {}
        for name, (blocks, kind) in sets.items():
            s0 = time.perf_counter()
            sc[name], wt[name] = {}, {}
            for b in BUDGETS:
                bn = budget_name(b)
                vals, ws = [], []
                for r, (labelled, te) in enumerate(splits):
                    v, w = probe_once(family, blocks, kind, labelled[bn], te, y, classification,
                                      seed + r, nl)
                    vals.append(v)
                    ws.append(w)
                sc[name][bn] = vals
                if kind == 'pair':
                    wt[name][bn] = ws
            secs[name] = time.perf_counter() - s0
            print(f'probe {table} s{seed} {family} {tname} {name} '
                  + ' '.join(f'{k}={np.mean(v):.3f}' for k, v in sc[name].items())
                  + f' {secs[name]:.0f}s', flush=True)
        result['scores'][tname], result['weights'][tname], result['seconds'][tname] = sc, wt, secs
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, default=float))
    return str(path)


# ------------------------------------------------------------------ analysis

def _load(out):
    res = {}
    for p in sorted((Path(out) / 'raw').glob('*.json')):
        d = json.loads(p.read_text())
        res[(d['table'], d['seed'], d['family'])] = d
    return res


def _cell(vals):
    m, h = ci95(vals)
    return f'{100 * m:+.1f} ± {100 * h:.1f}' if np.isfinite(h) else f'{100 * m:+.1f}'


def analyze(out=OUT):
    out = Path(out)
    res = _load(out)
    budgets = [budget_name(b) for b in BUDGETS]
    summary = {}
    lines = ['# Anchor discard test (generated by `anchor_discards analyze`)', '',
             'Points (accuracy or R² × 100). Differences are paired within seed (mean over '
             'resplits), then mean ± 95 % t half-width over seeds. `A+X` uses the anchor-centred '
             'readout of each family (extra-block weight tuned, 0 allowed) for linear and kernel '
             'probes and the plain concatenation for the MLP.', '']
    tasks_of = {}
    for (t, s, fam), d in res.items():
        tasks_of.setdefault(t, list(d['tasks']))
    comps = ('+raw', '+first', '+rand')
    for table in [t for t in TABLES if t in tasks_of]:
        anchors = K2_ANCHORS if table == 'k2world' else ANCHORS
        for tname in tasks_of[table]:
            label = table if table != 'k2world' else f'k2world / {tname}'
            lines += [f'## {label}', '']
            for fam in FAMILIES:
                seeds = sorted(s for (t, s, f) in res if t == table and f == fam)
                if not seeds:
                    continue
                sc = lambda s, n, b: float(np.mean(res[(table, s, fam)]['scores'][tname][n][b]))  # noqa: E731
                lines += [f'**{fam}** ({len(seeds)} seeds)', '',
                          '| set | ' + ' | '.join(budgets) + ' |', '|---|' + '---|' * len(budgets)]
                sufs = ('', ':first') if fam == 'mlp' else ('', ':first', ':all')
                names = ['raw', 'rand'] + [f'{a}{suf}' for a in anchors for suf in sufs]
                for n in names:
                    lines.append(f'| {n} | ' + ' | '.join(
                        f'{100 * np.mean([sc(s, n, b) for s in seeds]):.1f}' for b in budgets) + ' |')
                lines += ['', '| difference | ' + ' | '.join(budgets) + ' |',
                          '|---|' + '---|' * len(budgets)]
                for a in anchors:
                    for c in comps + (() if fam == 'mlp' else (':all', )):
                        n = f'{a}{c}'
                        cells = []
                        for b in budgets:
                            vals = [sc(s, n, b) - sc(s, a, b) for s in seeds]
                            summary.setdefault(table, {}).setdefault(tname, {}).setdefault(
                                fam, {})[f'{n} - {a} / {b}'] = {'mean': float(np.mean(vals)),
                                                               'half_width': ci95(vals)[1],
                                                               'per_seed': vals}
                            cells.append(_cell(vals))
                        lines.append(f'| {n} − {a} | ' + ' | '.join(cells) + ' |')
                    if fam != 'mlp':
                        for c in ('+raw', '+first'):
                            n = f'{a}{c}'
                            w = [np.mean([np.mean(res[(table, s, fam)]['weights'][tname][n][b])
                                          for s in seeds]) for b in budgets]
                            summary[table][tname][fam][f'{n} mean weight'] = w
                lines.append('')
                if fam != 'mlp':
                    lines += ['Mean tuned extra-block weight (0 = anchor alone): ' + '; '.join(
                        f'{a}{c} ' + '/'.join(f'{v:.2f}' for v in
                                              summary[table][tname][fam][f'{a}{c} mean weight'])
                        for a in anchors for c in ('+raw', '+first')), '']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, default=float))
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')
    return summary


# ------------------------------------------------------------------ main

def _run(fn, jobs, workers):
    if workers <= 1:
        for j in jobs:
            print(fn(j), flush=True)
        return
    with Pool(workers) as p:
        for r in p.imap_unordered(fn, jobs):
            print(r, flush=True)


# Slowest first so the pool's tail is short.
COST_ORDER = ('adult', 'diamonds', 'california-housing', 'synthetic', 'k2world', 'abalone', 'digits')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('features', 'probe', 'analyze'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tables', nargs='*', default=list(TABLES))
    ap.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    ap.add_argument('--families', nargs='*', default=list(FAMILIES))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    tables = sorted(a.tables, key=lambda t: COST_ORDER.index(t) if t in COST_ORDER else 99)
    if a.stage == 'features':
        _run(features_unit, [(t, s, str(FEATURES)) for s in a.seeds for t in tables], a.workers)
    elif a.stage == 'probe':
        order = {'mlp': 0, 'kernel': 1, 'linear': 2}
        jobs = [(t, s, f, a.out) for f in sorted(a.families, key=order.get) for s in a.seeds
                for t in tables]
        _run(probe_unit, jobs, a.workers)
    else:
        analyze(a.out)


if __name__ == '__main__':
    main()
