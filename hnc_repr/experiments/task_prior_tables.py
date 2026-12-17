"""R7 T6: does the learned task-covariance prior help on real tables?

T1 (``task_prior.py``) found that a prior built from auxiliary readouts helps
few-label probes strongly in the R6 synthetic world, but it reduces to ridge
on the features plus the stacked auxiliary predictions and needs auxiliary
tasks that share the target's latents. Here the auxiliary tasks come from the
table itself: a few columns are held out of the inputs and become auxiliary
labels, observed on many rows (the partitions not used for probing), while the
real target has 16-128 labels.

Setup per (table, seed), frozen splits from ``data/manifests``:

* Inputs ``X``: every column except the target and the held-out auxiliary
  columns (``CONFIGS``), encoded with ``datasets.encode`` statistics from the
  pretraining partition.
* Anchor: the K3 wide VIME encoder (4 residual blocks of width 256, 10k
  steps, lr 3e-4) pretrained on ``X`` of the pretraining partition only.
* Auxiliary rows: partitions 0-2 (pretrain, steer, source holdout), with the
  held-out columns as labels (standardised; heavy-tailed columns log1p first).
  The ``gen`` bank adds squares, pairwise products and above-median indicators
  of the held-out columns.
* Auxiliary predictors, fit on the auxiliary rows only: ridge on ``X``
  (``lin``, inside the span of the raw columns), ridge on the anchor's four
  taps (``anc``, 1024 dims) and gradient boosting on ``X`` (``gbm``).
* Probe rows: label subsets of 16 / 32 / 64 / 128 rows (20 resplits, RNG
  91000 + seed) and the full probe-train partition; evaluation on the
  probe-test partition. Kernel ridge with the penalty, and the prior weight or
  mixing weight where there is one, chosen by exact leave-one-out on the
  labelled rows (``loo``) or by marginal likelihood (``ev``). Nothing is chosen
  with test rows.

Methods: ``raw``; ``anchor`` (last tap); ``layers`` (all taps);
``anchor+raw`` (kernel mixture, weight chosen); ``stack:<src>`` (ridge on the
standardised raw columns and the auxiliary predictions, no prior weight);
``aux:<src>`` (auxiliary predictions alone); ``prior:<src>`` (the T1 prior,
``(1 - alpha) K_raw + alpha K_P``); ``prior:anc@anchor+raw`` (base kernel the
equal mixture of raw and anchor); ``noise`` (the prior built from permuted
auxiliary labels, which should cost nothing); ``oracle`` (raw columns plus the
true held-out columns at test time, the information the auxiliary columns
carry when they are observed).

    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.task_prior_tables features --workers 4
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.task_prior_tables run --workers 4
    python -m hnc_repr.experiments.task_prior_tables analyze
"""
import argparse
import json
import os
import time
import warnings
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import task_prior as tp

OUT = Path('results/r7_task_prior_tables')
FEATURES = Path('runs/r7_task_prior_tables')     # git-ignored
SEEDS = (0, 1, 2)
BUDGETS = (16, 32, 64, 128, None)
RESPLITS = 20
MIX = (0.0, 0.25, 0.5, 0.75, 1.0)
PCS = (1, 2, 4, 8, 16)
LOG1P = {'total_rooms', 'capital_gain', 'capital_loss'}

# table -> held-out auxiliary columns (all numeric). Chosen from domain knowledge
# as columns plausibly related to the target, before looking at any probe result.
CONFIGS = {
    'abalone': ('shucked_weight', 'viscera_weight', 'shell_weight'),
    'california-housing': ('median_income', 'housing_median_age', 'total_rooms'),
    'diamonds': ('carat', 'x', 'y', 'z'),
    'adult': ('age', 'hours_per_week', 'capital_gain', 'capital_loss'),
}
TABLES = tuple(CONFIGS)
SOURCES = ('lin', 'anc', 'gbm')
BANKS = ('cols', 'gen')


def budget_name(b):
    return 'full' if b is None else f'l{b}'


# ------------------------------------------------------------------ data

def split_table(table, aux_columns):
    """Copy of ``table`` without ``aux_columns`` and the raw held-out values (n x k)."""
    from dataclasses import replace
    idx = [table.numeric_columns.index(c) for c in aux_columns]
    keep = [j for j in range(len(table.numeric_columns)) if j not in idx]
    held = table.numeric[:, idx].astype(float)
    inputs = replace(table, numeric=table.numeric[:, keep],
                     numeric_columns=[table.numeric_columns[j] for j in keep])
    return inputs, held


def aux_labels(held, names, rows):
    """Standardised auxiliary labels (log1p for heavy-tailed columns), stats from ``rows``."""
    a = held.copy()
    for j, c in enumerate(names):
        if c in LOG1P:
            a[:, j] = np.log1p(np.clip(a[:, j], 0, None))
    med = np.nanmedian(a[rows], 0)
    a = np.where(np.isfinite(a), a, med)
    return (a - a[rows].mean(0)) / (a[rows].std(0) + 1e-9)


def generated_bank(a, rows):
    """Columns, squares, pairwise products and above-median indicators, all standardised."""
    cols = [a, a ** 2]
    cols += [(a[:, i] * a[:, j])[:, None] for i, j in combinations(range(a.shape[1]), 2)]
    cols.append((a > np.median(a[rows], 0)).astype(float))
    g = np.concatenate(cols, axis=1)
    return (g - g[rows].mean(0)) / (g[rows].std(0) + 1e-9)


def gbm_predictions(x, y, fit_rows, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = np.empty((len(x), y.shape[1]))
    for t in range(y.shape[1]):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, early_stopping=True,
                                          validation_fraction=0.15, random_state=seed)
        out[:, t] = m.fit(x[fit_rows], y[fit_rows, t]).predict(x)
    return out


# ------------------------------------------------------------------ features

def features_unit(args):
    table_name, seed, out_dir = args
    path = Path(out_dir) / f'{table_name}_s{seed}.npz'
    if path.exists():
        return str(path)
    import torch
    from ..datasets import encode, get_splits, load_table
    from ..pretraining import PretrainConfig
    from ..ssl_anchors import SSLConfig, pretrain_ssl
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    names = CONFIGS[table_name]
    table = load_table(table_name)
    parts = get_splits(table_name, seed)
    inputs, held = split_table(table, names)
    x = encode(inputs, parts[0]).x
    aux_rows = np.concatenate(parts[:3])
    t0 = time.perf_counter()
    model, _ = pretrain_ssl(x[parts[0]], SSLConfig(objective='vime'),
                            PretrainConfig(steps=10000, lr=3e-4, seed=seed))
    secs = time.perf_counter() - t0
    with torch.no_grad():
        taps = model(x)[1]
    taps = taps.numpy().astype(np.float32)
    last = taps[:, model.tap_slices[-1]]
    xn = x.numpy().astype(np.float64)
    a = aux_labels(held, names, aux_rows)
    np.savez(path, raw=xn, last=last, taps=taps, aux=a, y=np.asarray(table.y, dtype=float),
             parts=np.array([len(p) for p in parts]), order=np.concatenate(parts))
    meta = dict(table=table_name, seed=seed, aux_columns=list(names), inputs=x.shape[1],
                anchor_seconds=secs, task=table.task)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(f'features {table_name} s{seed} {x.shape} anchor {secs:.0f}s', flush=True)
    return str(path)


def load_features(table_name, seed, out_dir=FEATURES):
    d = np.load(Path(out_dir) / f'{table_name}_s{seed}.npz')
    sizes, order = d['parts'], d['order']
    bounds = np.cumsum(np.concatenate([[0], sizes]))
    parts = [order[bounds[i]:bounds[i + 1]] for i in range(len(sizes))]
    return {k: d[k] for k in ('raw', 'last', 'taps', 'aux', 'y')}, parts


# ------------------------------------------------------------------ predictors and views

def aux_predictions(f, parts, seed, rng):
    """{(source, bank): predictions on every row}, plus the permuted-label noise bank."""
    aux_rows = np.concatenate(parts[:3])
    banks = {'cols': f['aux'], 'gen': generated_bank(f['aux'], aux_rows)}
    out, r2 = {}, {}
    for bank, a in banks.items():
        ya = a[aux_rows]
        out[('lin', bank)], _, r2[('lin', bank)] = tp.aux_readouts(f['raw'], ya, aux_rows, aux_rows)
        out[('anc', bank)], _, r2[('anc', bank)] = tp.aux_readouts(f['taps'], ya, aux_rows, aux_rows)
        out[('gbm', bank)] = gbm_predictions(f['raw'], a, aux_rows, seed)
    perm = rng.permutation(len(aux_rows))
    out[('noise', 'gen')], _, r2[('noise', 'gen')] = tp.aux_readouts(
        f['taps'], banks['gen'][aux_rows][perm], aux_rows, aux_rows)
    return out, {k: np.asarray(v).tolist() for k, v in r2.items()}, banks


def probe_views(f, preds, banks, probe_rows):
    """name -> view (rows = probe rows) for every kernel the methods use."""
    def std(m):
        return tp.standardise(m[probe_rows])
    raw = std(f['raw'])
    pcs = tp.principal_components(f['raw'][probe_rows], k=max(PCS))
    views = {f'pc{k}': tp.as_view(pcs[:, :k]) for k in PCS if k <= pcs.shape[1]}
    views.update({'raw': tp.as_view(raw), 'anchor': tp.as_view(std(f['last'])),
             'layers': tp.as_view(std(f['taps'])),
             'oracle': tp.as_view(np.concatenate([raw, std(f['aux'])], 1))})
    for (src, bank), p in preds.items():
        ps = std(p)
        views[f'P:{src}:{bank}'] = tp.as_view(ps)
        views[f'S:{src}:{bank}'] = tp.as_view(np.concatenate([raw, ps], 1))
    return views


def methods(views):
    """name -> list of kernel recipes; a recipe is a list of (weight, view name)."""
    m = {'raw': [[(1, 'raw')]], 'anchor': [[(1, 'anchor')]], 'layers': [[(1, 'layers')]],
         'anchor+raw': [[(1 - b, 'raw'), (b, 'anchor')] for b in MIX],
         'pca': [[(1, k)] for k in views if k.startswith('pc')],
         'oracle': [[(1, 'oracle')]]}
    for src in SOURCES:
        for bank in BANKS:
            tag = f'{src}:{bank}'
            m[f'stack:{tag}'] = [[(1, f'S:{tag}')]]
            m[f'aux:{tag}'] = [[(1, f'P:{tag}')]]
            m[f'prior:{tag}'] = [[(1 - a, 'raw'), (a, f'P:{tag}')] for a in tp.ALPHAS]
    m['prior:anc:gen@anchor+raw'] = [[((1 - a) / 2, 'raw'), ((1 - a) / 2, 'anchor'),
                                      (a, 'P:anc:gen')] for a in tp.ALPHAS]
    m['noise'] = [[(1 - a, 'raw'), (a, 'P:noise:gen')] for a in tp.ALPHAS]
    return m


def label_subsets(y_train_rows, classification, seed):
    """{budget name: list of RESPLITS index arrays into the probe-train rows}."""
    rng = np.random.default_rng(91000 + seed)
    n = len(y_train_rows)
    out = {}
    for b in BUDGETS:
        if b is None:
            out['full'] = [np.arange(n)]
            continue
        subs = []
        while len(subs) < RESPLITS:
            s = rng.choice(n, b, replace=False)
            if classification and len(np.unique(y_train_rows[s])) < 2:
                continue
            subs.append(s)
        out[budget_name(b)] = subs
    return out


def score(pred, y, classification):
    from sklearn.metrics import roc_auc_score
    r2 = float(tp.r2_columns(pred[:, None], y[:, None])[0])
    if classification:
        return {'r2': r2, 'auc': float(roc_auc_score(y, pred))}
    return {'r2': r2}


def run_unit(args):
    table_name, seed, feat_dir, out_dir = args
    path = Path(out_dir) / 'raw' / f'{table_name}_s{seed}.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    t0 = time.perf_counter()
    f, parts = load_features(table_name, seed, feat_dir)
    meta = json.loads((Path(feat_dir) / f'{table_name}_s{seed}.json').read_text())
    classification = meta['task'] == 'classification'
    preds, aux_r2, banks = aux_predictions(f, parts, seed, np.random.default_rng(seed + 31))
    probe_rows = np.concatenate([parts[3], parts[4]])
    ntr = len(parts[3])
    views = probe_views(f, preds, banks, probe_rows)
    y = f['y'][probe_rows]
    ytr, yte = y[:ntr], y[ntr:]
    test = np.arange(ntr, len(probe_rows))
    # relatedness: full-label R2 of the target from each auxiliary bank's true values
    related = {}
    for bank, a in banks.items():
        ab = tp.standardise(a[probe_rows])
        ab = np.clip(ab, ab[:ntr].min(0), ab[:ntr].max(0))  # outlying test rows blow up products
        kv = tp.as_view(ab)
        pr = tp.select_predict([tp.gram(kv, np.arange(ntr), test)], ytr[:, None])[0][:, 0]
        related[bank] = score(pr, yte, classification)['r2']
    meths = methods(views)
    subsets = label_subsets(ytr, classification, seed)
    res = {m: {bn: {'loo': [], 'ev': []} for bn in subsets} for m in meths}
    chosen = {m: {bn: {'loo': [], 'ev': []} for bn in subsets} for m in meths}
    for bn, subs in subsets.items():
        for s in subs:
            lab = s
            grams = {k: tp.gram(v, lab, test) for k, v in views.items()}
            for m, recipes in meths.items():
                cands = [(sum(w * grams[v][0] for w, v in r), sum(w * grams[v][1] for w, v in r))
                         for r in recipes]
                out = tp.select_predict(cands, ytr[lab][:, None], modes=('task', 'evidence'))
                for mode, key in (('task', 'loo'), ('evidence', 'ev')):
                    pred, ci, _ = out[mode]
                    res[m][bn][key].append(score(pred[:, 0], yte, classification))
                    chosen[m][bn][key].append(int(ci[0]))
    result = dict(table=table_name, seed=seed, meta=meta, aux_r2=aux_r2, relatedness=related,
                  scores=res, chosen=chosen, seconds=time.perf_counter() - t0,
                  aux_r2_names=[list(k) for k in aux_r2])
    result['aux_r2'] = {f'{k[0]}:{k[1]}': v for k, v in aux_r2.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print(f'run {table_name} s{seed} {result["seconds"]:.0f}s', flush=True)
    return str(path)


# ------------------------------------------------------------------ analysis

def _load(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / 'raw').glob('*.json'))]


def table_rows(units, metric, mode, order, stat=np.mean):
    """{table: {method: {budget: [per-seed ``stat`` over resplits]}}}."""
    out = {}
    for u in units:
        t = out.setdefault(u['table'], {})
        for m in order:
            for bn, d in u['scores'][m].items():
                t.setdefault(m, {}).setdefault(bn, []).append(
                    float(stat([s[metric] for s in d[mode]])))
    return out


def analyze(out=OUT):
    units = _load(out)
    order = ['raw', 'pca', 'anchor', 'layers', 'anchor+raw']
    order += [f'{k}:{s}:{b}' for s in SOURCES for b in BANKS for k in ('aux', 'stack', 'prior')]
    order += ['prior:anc:gen@anchor+raw', 'noise', 'oracle']
    bns = [budget_name(b) for b in BUDGETS]
    dbs = [b for b in ('l16', 'l64', 'l128') if b in bns]
    md = ['# R7 T6 task prior on real tables: tables', '',
          'Mean over seeds 0-2 of the mean over 20 label resplits (one at full). '
          'Columns are label budgets. Differences are against `raw` (same splits).', '']
    summary = {}
    for mode, stat in (('loo', 'mean'), ('loo', 'median'), ('ev', 'mean')):
        for table in TABLES:
            us = [u for u in units if u['table'] == table]
            if not us:
                continue
            metric = 'auc' if us[0]['meta']['task'] == 'classification' else 'r2'
            rows = table_rows(us, metric, mode, order, getattr(np, stat))[table]
            md += [f'## {table} ({metric}, selection {mode}, {stat} over resplits, '
                   f'seeds {len(us)})', '',
                   '| method | ' + ' | '.join(bns) + ' | minus raw @' + ' / '.join(b[1:] for b in dbs) + ' |',
                   '|' + '---|' * (len(bns) + 2)]
            for m in order:
                v = [np.mean(rows[m][b]) for b in bns]
                d = [np.mean(np.array(rows[m][b]) - np.array(rows['raw'][b]))
                     for b in dbs]
                md.append(f'| {m} | ' + ' | '.join(f'{x:.3f}' for x in v)
                          + ' | ' + ' / '.join(f'{x:+.3f}' for x in d) + ' |')
                summary.setdefault(f'{mode}_{stat}', {}).setdefault(table, {})[m] = dict(zip(bns, v))
            md.append('')
    md += ['## Auxiliary predictability and relatedness', '',
           '| table | seed | aux LOO R2 lin / anc (cols) | relatedness R2 cols / gen |', '|---|---|---|---|']
    for u in units:
        a = u['aux_r2']
        md.append(f"| {u['table']} | {u['seed']} | "
                  + ', '.join(f'{x:.2f}' for x in a['lin:cols']) + ' / '
                  + ', '.join(f'{x:.2f}' for x in a['anc:cols'])
                  + f" | {u['relatedness']['cols']:.2f} / {u['relatedness']['gen']:.2f} |")
    md += ['', '## Selected prior weight (median alpha over resplits and seeds, loo)', '',
           '| table | method | ' + ' | '.join(bns) + ' |', '|' + '---|' * (len(bns) + 2)]
    for table in TABLES:
        us = [u for u in units if u['table'] == table]
        for m in ('prior:lin:gen', 'prior:anc:gen', 'prior:gbm:gen', 'noise'):
            if not us:
                continue
            md.append(f'| {table} | {m} | ' + ' | '.join(
                f"{np.median([tp.ALPHAS[c] for u in us for c in u['chosen'][m][b]['loo']]):.2f}"
                for b in bns) + ' |')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'tables.md').write_text('\n'.join(md) + '\n')
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('\n'.join(md))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('features', 'run', 'analyze'))
    p.add_argument('--tables', nargs='*', default=list(TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=list(SEEDS))
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    if a.stage == 'analyze':
        return analyze()
    FEATURES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'features':
        jobs, fn = [(t, s, str(FEATURES)) for t in a.tables for s in a.seeds], features_unit
    else:
        jobs, fn = [(t, s, str(FEATURES), str(OUT)) for t in a.tables for s in a.seeds], run_unit
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.workers == 1:
        for j in jobs:
            fn(j)
    else:
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(fn, jobs):
                print('done', r, flush=True)


if __name__ == '__main__':
    main()
