"""F3: stronger anchor pretraining, then a fair HNC retest.

Stage 1 (anchor quality). For every table and seed, pretrain anchors over a
grid of recipes (``pretraining.pretrain_strong``: step budget, width, mask-loss
weighting, linear or MLP heads; early stopping on an SSL validation split of
the pretraining partition) and record SSL metrics on the source hold-out
partition plus tuned-probe scores, next to the raw linear probe and the round 1
anchor (``tabular.pretrain``, 300 steps, width 64). One recipe per table size
class is then chosen from SSL validation reconstruction error only (no
downstream labels).

Stage 2 (fair retest). With the chosen recipe, build HNC banks (residual and
logdet steering) and the full control set of the round 2 shared rules: anchor,
raw linear, raw + anchor, duplicated anchor (m + 1 copies), independent
ensemble (anchor + m independently pretrained anchors), and a single wider
anchor with embedding 16 (m + 1). Every bank is probed on the same splits.

Probes follow E2's pool design: probe-train and probe-test are pooled and split
50/50 ``repeats`` times (stratified for classification); "full" trains on the
whole train half, "l64" on a 64-row subset of it. Classification uses
``evaluation.tuned_probe`` (nested C); regression uses ``tuned_ridge`` below
(same block scaling, alpha by efficient leave-one-out on the labelled rows).

Usage:
    python -m hnc_repr.experiments.strong_anchor stage1 --workers 4
    python -m hnc_repr.experiments.strong_anchor select
    python -m hnc_repr.experiments.strong_anchor stage2 --workers 4
    python -m hnc_repr.experiments.strong_anchor analyze
"""
import argparse
import itertools
import json
import math
import os
import time
import warnings
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from ..core import continuation_step
from ..datasets import available, encode, get_splits, load_table
from ..evaluation import BlockTransform, tuned_probe
from ..objectives import logdet_gain, residual_novelty
from ..pretraining import PretrainConfig, mask_pos_weight, pretrain_strong, ssl_metrics
from ..tabular import corrupt, functional_model, load_data, preprocess, pretrain, split_indices
from .h2_pareto import probe_splits as stratified_splits

OUT = Path('results/f3_strong_anchor')
TABLES = ('synthetic', 'breast-cancer') + tuple(available())
SMALL_ROWS = 1000                      # tables below this row count form the "small" class
ALPHAS = tuple(np.logspace(-3, 3, 7))
GRID = dict(steps=(300, 3000, 10000), width=(64, 256), balanced_mask=(False, True),
            heads=('linear', 'mlp'))
STAGE2 = dict(members=4, steps=20, steering_size=256, cg_steps=50, damping=1e-3,
              step_size=0.1, tolerance=1e-3, corruption=0.3, objectives=('residual', 'logdet'))


def bank_sizes():
    return sorted({2, STAGE2['members']})


def size_class(n_rows):
    return 'small' if n_rows < SMALL_ROWS else 'large'


def grid_configs():
    keys = list(GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*(GRID[k] for k in keys))]


def recipe_key(cfg):
    return (f"s{cfg['steps']}_w{cfg['width']}_{'bal' if cfg['balanced_mask'] else 'unw'}"
            f"_{cfg['heads']}")


# ------------------------------------------------------------------ data and probes

def load_task(name, seed):
    """Encoded features, targets, the five partitions and the task type for one table."""
    if name in ('synthetic', 'breast-cancer'):
        raw, y = load_data(name, None, None, seed)
        parts = split_indices(len(raw), seed)
        return dict(x=preprocess(raw, parts[0]), y=np.asarray(y), parts=parts,
                    task='classification', rows=len(y))
    table = load_table(name)
    parts = get_splits(name, seed)
    return dict(x=encode(table, parts[0]).x, y=np.asarray(table.y), parts=parts,
                task=table.task, rows=len(table.y))


def regression_splits(n, seed, repeats, budget):
    rng = np.random.default_rng(seed + 7919)
    out = []
    for _ in range(repeats):
        p = rng.permutation(n)
        train, test = p[:n // 2], p[n // 2:]
        out.append((train, test, rng.permutation(train)[:budget]))
    return out


def tuned_ridge(train_blocks, test_blocks, y_train, y_test, *, alphas=ALPHAS, clip=False):
    """Ridge probe with the ``tuned_probe`` block scaling; alpha by leave-one-out on train rows.

    With ``clip=True`` each transformed test feature is clipped to the range it
    takes on the labelled training rows (a label-free, train-only fit). This
    stops a few out-of-range rows from producing extreme linear extrapolations,
    which on diamonds turn an R² near 0.9 into large negative values on some
    resplits.
    """
    tf = BlockTransform().fit(train_blocks)
    xtr, xte = tf.transform(train_blocks), tf.transform(test_blocks)
    if clip:
        xte = np.clip(xte, xtr.min(axis=0), xtr.max(axis=0))
    mu, sd = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
    model = RidgeCV(alphas=alphas).fit(xtr, (y_train - mu) / sd)
    pred = model.predict(xte) * sd + mu
    return {'r2': float(r2_score(y_test, pred)), 'alpha': float(model.alpha_)}


class Prober:
    """Paired probe splits over the pooled probe partitions of one (table, seed)."""

    def __init__(self, task, seed, repeats=10, budget=64):
        parts = task['parts']
        self.idx = np.concatenate([parts[3], parts[4]])
        self.y = task['y'][self.idx]
        self.x = task['x'][self.idx]
        self.classification = task['task'] == 'classification'
        self.seed, self.budget = seed, budget
        self.splits = (stratified_splits(self.y, seed, repeats, budget) if self.classification
                       else regression_splits(len(self.y), seed, repeats, budget))

    @torch.no_grad()
    def features(self, model_or_run, theta=None):
        if theta is None:
            return model_or_run(self.x)[1].numpy()
        return model_or_run(theta, self.x)[1].numpy()

    def score(self, blocks):
        """Mean probe score per label budget over the paired resplits.

        Regression also reports ``<budget>_noclip``; the primary ``<budget>``
        score clips test features to the labelled rows' range (see
        ``tuned_ridge``). Stage 1 stored unclipped regression scores only;
        ``stage1_reprobe`` adds clipped ones for the anchors in the report.
        """
        out = {}
        for name, which in (('full', 0), (f'l{self.budget}', 2)):
            vals, noclip = [], []
            for split in self.splits:
                tr, te = split[which], split[1]
                a, b = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
                if self.classification:
                    vals.append(tuned_probe(a, b, self.y[tr], self.y[te], seed=self.seed)['accuracy'])
                else:
                    vals.append(tuned_ridge(a, b, self.y[tr], self.y[te], clip=True)['r2'])
                    noclip.append(tuned_ridge(a, b, self.y[tr], self.y[te])['r2'])
            out[name] = float(np.mean(vals))
            if noclip:
                out[f'{name}_noclip'] = float(np.mean(noclip))
        return out


@torch.no_grad()
def holdout_ssl(model, task, seed, corruption=0.3):
    """Unweighted SSL metrics on the source hold-out partition with frozen corruption."""
    parts, x = task['parts'], task['x']
    hold, pool = x[parts[2]], x[parts[0]]
    gen = torch.Generator().manual_seed(seed + 4242)
    hx = torch.cat([hold, hold])
    hc, hm = corrupt(hx, pool, corruption, gen)
    return ssl_metrics(model, hx, hc, hm)


# ------------------------------------------------------------------ stage 1

def stage1_unit(args):
    table, seed, out = args
    path = Path(out) / 'stage1' / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    pool = task['x'][task['parts'][0]]
    prober = Prober(task, seed)
    raw_feats = prober.x.numpy()
    t = time.perf_counter()
    old = pretrain(pool, 64, 16, 300, seed, 0.3)
    old_time = time.perf_counter() - t
    result = dict(table=table, seed=seed, task=task['task'], rows=task['rows'],
                  size_class=size_class(task['rows']), columns=int(task['x'].shape[1]),
                  pretrain_rows=int(len(pool)), probe_pool=int(len(prober.y)),
                  raw=prober.score([raw_feats]),
                  old_anchor=dict(probe=prober.score([prober.features(old)]),
                                  holdout=holdout_ssl(old, task, seed), wall_time=old_time),
                  recipes={})
    for cfg in grid_configs():
        model, log = pretrain_strong(pool, PretrainConfig(seed=seed, **cfg))
        log.pop('history')
        result['recipes'][recipe_key(cfg)] = dict(
            config=cfg, log=log, holdout=holdout_ssl(model, task, seed),
            probe=prober.score([prober.features(model)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'stage1 {table} s{seed} done', flush=True)
    return str(path)


def stage1_reprobe_unit(args):
    """Re-probe raw, the round 1 anchor and the selected recipe with clipped ridge (regression only).

    Pretraining is deterministic, so the selected anchor is the stage 1 model;
    ``matches_stage1`` checks that its unclipped score equals the stored one.
    """
    table, seed, recipes, out = args
    path = Path(out) / 'stage1' / 'reprobe' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    pool = task['x'][task['parts'][0]]
    prober = Prober(task, seed)
    rec = recipes[size_class(task['rows'])]
    model, _ = pretrain_strong(pool, PretrainConfig(seed=seed, **rec['config']))
    old = pretrain(pool, 64, 16, 300, seed, 0.3)
    stored = json.loads((Path(out) / 'stage1' / 'raw' / f'{table}_s{seed}.json').read_text())
    res = dict(table=table, seed=seed, recipe=rec['recipe'], raw=prober.score([prober.x.numpy()]),
               old_anchor=prober.score([prober.features(old)]), new_anchor=prober.score([prober.features(model)]))
    res['matches_stage1'] = bool(np.isclose(res['new_anchor']['full_noclip'],
                                            stored['recipes'][rec['recipe']]['probe']['full']))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return str(path)


def select_recipes(out=OUT):
    """Choose one recipe per size class by mean rank of SSL validation reconstruction MSE.

    Ranks are taken within each (table, seed), so tables with different scales
    count equally; only SSL validation rows of the pretraining partition are
    used. Ties in mean rank go to the cheaper (fewer steps, narrower) recipe.
    """
    units = [json.loads(p.read_text()) for p in sorted((Path(out) / 'stage1' / 'raw').glob('*.json'))]
    ranks = {}
    for u in units:
        keys = list(u['recipes'])
        vals = np.array([u['recipes'][k]['log']['val']['reconstruction_mse'] for k in keys])
        order = vals.argsort().argsort() + 1
        for k, r in zip(keys, order):
            ranks.setdefault(u['size_class'], {}).setdefault(k, []).append(int(r))
    chosen = {}
    for cls, rk in ranks.items():
        cost = {k: next(u['recipes'][k]['config'] for u in units if k in u['recipes']) for k in rk}
        best = min(rk, key=lambda k: (np.mean(rk[k]), cost[k]['steps'], cost[k]['width']))
        chosen[cls] = dict(recipe=best, config=cost[best],
                           mean_rank={k: float(np.mean(v)) for k, v in sorted(rk.items(),
                                                                             key=lambda kv: np.mean(kv[1]))},
                           tables=sorted({u['table'] for u in units if u['size_class'] == cls}))
    path = Path(out) / 'stage1' / 'selection.json'
    path.write_text(json.dumps(chosen, indent=1))
    return chosen


# ------------------------------------------------------------------ stage 2

def _novelty(run, theta, previous, rows):
    z = run(theta, rows)[1]
    e = torch.cat([r(t, rows)[1] for r, t in previous], dim=1)
    return float(residual_novelty(z, e))


def stage2_unit(args):
    table, seed, recipes, out = args
    path = Path(out) / 'stage2' / 'raw' / f'{table}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    cfg = STAGE2
    task = load_task(table, seed)
    recipe = PretrainConfig(**recipes[size_class(task['rows'])]['config'])
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:cfg['steering_size']], x[parts[2]]
    oos = torch.cat([pool, hold])                     # clean rows disjoint from steering rows
    gen = torch.Generator().manual_seed(seed + 42)
    sc, _ = corrupt(steer, pool, cfg['corruption'], gen)
    hc, _ = corrupt(hold, pool, cfg['corruption'], gen)
    sx, hx = torch.cat([steer, sc]), torch.cat([hold, hc])
    gen_state = gen.get_state()
    prober = Prober(task, seed)

    def pre(seed_, **kw):
        t = time.perf_counter()
        model, log = pretrain_strong(pool, recipe, seed=seed_, **kw)
        return model, time.perf_counter() - t, log

    anchor, anchor_time, anchor_log = pre(seed)
    t0, run = functional_model(anchor)
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
    feats = {'anchor': prober.features(run, t0), 'raw': prober.x.numpy()}
    times = {'anchor': anchor_time, 'independent': [], 'wide': {}}
    # Controls: independent anchors and single wider anchors.
    ind_feats = []
    for i in range(cfg['members']):
        model, wall, _ = pre(seed + 100 + i)
        ind_feats.append(prober.features(model))
        times['independent'].append(wall)
    wide_feats = {}
    for m in bank_sizes():
        model, wall, _ = pre(seed, embedding=recipe.embedding * (m + 1))
        wide_feats[m] = prober.features(model)
        times['wide'][m] = wall
    # HNC banks.
    hnc, member_logs = {}, {}
    output = lambda v: run(v, sx)[0]  # noqa: E731
    for name in cfg['objectives']:
        g = torch.Generator()
        g.set_state(gen_state.clone())
        members, logs = [t0], []
        for i in range(cfg['members']):
            start = time.perf_counter()
            with torch.no_grad():
                blocks = [run(t, steer)[1] for t in members]
            existing = torch.cat(blocks, dim=1)

            def objective(t, existing=existing):
                z = run(t, steer)[1]
                return logdet_gain(z, existing) if name == 'logdet' else residual_novelty(z, existing)
            t, steps = t0.clone(), []
            for s in range(cfg['steps']):
                t, info = continuation_step(t, output, teacher, None if s == 0 else objective,
                                            damping=cfg['damping'], step_size=cfg['step_size'],
                                            cg_steps=cfg['cg_steps'], tolerance=cfg['tolerance'],
                                            generator=g, diagnostics=True)
                steps.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                                                       'cg_relative_residual', 'cg_iterations',
                                                       'restore_iterations', 'projected_cosine')})
            wall = time.perf_counter() - start
            prev = [(run, p) for p in members]
            with torch.no_grad():
                pred = run(t, hx)[0]
                logs.append(dict(
                    member=i + 1, wall_time=wall,
                    accepted_steps=int(sum(s['accepted'] for s in steps)),
                    mean_cg_relative_residual=float(np.mean([s['cg_relative_residual'] for s in steps])),
                    mean_projected_cosine=float(np.mean([s['projected_cosine'] for s in steps])),
                    heldout_teacher_mse=float((pred - hold_teacher).square().mean()),
                    steering_teacher_mse=float((run(t, sx)[0] - teacher).square().mean()),
                    novelty_in_sample=_novelty(run, t, prev, steer),
                    novelty_out_of_sample=_novelty(run, t, prev, oos),
                    novelty_vs_anchor_out_of_sample=_novelty(run, t, prev[:1], oos),
                    relative_weight_distance=float((t - t0).norm() / t0.norm())))
            members.append(t)
        hnc[name] = [prober.features(run, t) for t in members[1:]]
        member_logs[name] = logs
    # Paired probe scores of every bank on the same splits.
    a, r = feats['anchor'], feats['raw']
    banks = {'anchor': [a], 'raw': [r], 'raw+anchor': [r, a]}
    for m in bank_sizes():
        banks[f'duplicate_{m}'] = [a] * (m + 1)
        banks[f'independent_{m}'] = [a] + ind_feats[:m]
        banks[f'wide_{m}'] = [wide_feats[m]]
        for name in cfg['objectives']:
            banks[f'{name}_{m}'] = [a] + hnc[name][:m]
    scores = {k: prober.score(v) for k, v in banks.items()}
    result = dict(table=table, seed=seed, task=task['task'], rows=task['rows'],
                  size_class=size_class(task['rows']), recipe=asdict(recipe), stage2=dict(cfg),
                  anchor_log={k: v for k, v in anchor_log.items() if k != 'history'},
                  anchor_holdout=holdout_ssl(anchor, task, seed),
                  parameters=int(t0.numel()), probe_pool=int(len(prober.y)),
                  scores=scores, members=member_logs, times=times)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'stage2 {table} s{seed} done', flush=True)
    return str(path)


# ------------------------------------------------------------------ analysis

def ci95(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float('nan')
    from scipy.stats import t as student_t
    return float(v.mean()), float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def fmt(ci, scale=100, digits=1):
    m, h = ci
    return f'{m * scale:+.{digits}f} ± {h * scale:.{digits}f}'


def _load(out, stage):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / stage / 'raw').glob('*.json'))]


def analyze_stage1(out=OUT):
    units = _load(out, 'stage1')
    sel = json.loads((Path(out) / 'stage1' / 'selection.json').read_text())
    by_table = {}
    for u in units:
        by_table.setdefault(u['table'], []).append(u)
    rows, md = [], []
    md.append('| table | class | metric | raw full | old anchor full | new anchor full | new − raw (full) '
              '| new − old (full) | raw l64 | old l64 | new l64 | new − raw (l64) | mask AUROC old → new '
              '| mask acc. new (majority) | recon MSE old → new | best step |')
    md.append('|' + '---|' * 16)
    for table in TABLES:
        us = sorted(by_table.get(table, []), key=lambda u: u['seed'])
        if not us:
            continue
        cls = us[0]['size_class']
        key = sel[cls]['recipe']
        get = lambda f: np.array([f(u) for u in us])  # noqa: E731
        rp = {u['seed']: json.loads(p.read_text()) for u in us
              if (p := Path(out) / 'stage1' / 'reprobe' / f"{table}_s{u['seed']}.json").exists()}
        if len(rp) == len(us):   # regression: clipped ridge scores from the re-probe
            raw = {b: get(lambda u: rp[u['seed']]['raw'][b]) for b in ('full', 'l64')}
            old = {b: get(lambda u: rp[u['seed']]['old_anchor'][b]) for b in ('full', 'l64')}
            new = {b: get(lambda u: rp[u['seed']]['new_anchor'][b]) for b in ('full', 'l64')}
        else:
            raw = {b: get(lambda u: u['raw'][b]) for b in ('full', 'l64')}
            old = {b: get(lambda u: u['old_anchor']['probe'][b]) for b in ('full', 'l64')}
            new = {b: get(lambda u: u['recipes'][key]['probe'][b]) for b in ('full', 'l64')}
        auc_old = get(lambda u: u['old_anchor']['holdout']['mask_auroc'])
        auc_new = get(lambda u: u['recipes'][key]['holdout']['mask_auroc'])
        acc_new = get(lambda u: u['recipes'][key]['holdout']['mask_accuracy'])
        maj = get(lambda u: u['recipes'][key]['holdout']['mask_majority'])
        rec_old = get(lambda u: u['old_anchor']['holdout']['reconstruction_mse'])
        rec_new = get(lambda u: u['recipes'][key]['holdout']['reconstruction_mse'])
        best_step = get(lambda u: u['recipes'][key]['log']['best_step'])
        # Best recipe in hindsight by full-label probe (reported only, never used for selection).
        oracle = max(us[0]['recipes'], key=lambda k: np.mean([u['recipes'][k]['probe']['full'] for u in us]))
        row = dict(table=table, size_class=cls, recipe=key, task=us[0]['task'], seeds=len(us),
                   raw=dict((b, float(v.mean())) for b, v in raw.items()),
                   old=dict((b, float(v.mean())) for b, v in old.items()),
                   new=dict((b, float(v.mean())) for b, v in new.items()),
                   new_minus_raw={b: ci95(new[b] - raw[b]) for b in raw},
                   new_minus_old={b: ci95(new[b] - old[b]) for b in raw},
                   mask_auroc_old=float(auc_old.mean()), mask_auroc_new=float(auc_new.mean()),
                   mask_accuracy_new=float(acc_new.mean()), mask_majority=float(maj.mean()),
                   recon_old=float(rec_old.mean()), recon_new=float(rec_new.mean()),
                   best_step_mean=float(best_step.mean()), clipped_probe=len(rp) == len(us),
                   reprobe_matches_stage1=all(r['matches_stage1'] for r in rp.values()) if rp else None,
                   oracle_recipe=oracle,
                   oracle_full=float(np.mean([u['recipes'][oracle]['probe']['full'] for u in us])))
        rows.append(row)
        metric = 'acc' if row['task'] == 'classification' else 'R²'
        md.append(f"| {table} | {cls} | {metric} | {raw['full'].mean():.3f} | {old['full'].mean():.3f} "
                  f"| {new['full'].mean():.3f} | {fmt(row['new_minus_raw']['full'])} "
                  f"| {fmt(row['new_minus_old']['full'])} | {raw['l64'].mean():.3f} | {old['l64'].mean():.3f} "
                  f"| {new['l64'].mean():.3f} | {fmt(row['new_minus_raw']['l64'])} "
                  f"| {auc_old.mean():.3f} → {auc_new.mean():.3f} | {acc_new.mean():.3f} ({maj.mean():.3f}) "
                  f"| {rec_old.mean():.3f} → {rec_new.mean():.3f} | {best_step.mean():.0f} |")
    # Per-recipe factor table: per-table seed means, then the median over tables (robust to
    # the unclipped diamonds ridge blow-ups stored in stage 1).
    recipe_rows = []
    for k in units[0]['recipes']:
        per_table = {t: (np.mean([u['recipes'][k]['probe']['full'] - u['raw']['full'] for u in by_table[t]]),
                         np.mean([u['recipes'][k]['probe']['full'] - u['old_anchor']['probe']['full']
                                  for u in by_table[t]])) for t in by_table}
        recipe_rows.append(dict(
            recipe=k, median_minus_raw_full=float(np.median([v[0] for v in per_table.values()])),
            median_minus_old_full=float(np.median([v[1] for v in per_table.values()])),
            tables_beating_raw=int(sum(v[0] > 0 for v in per_table.values())),
            tables_beating_old=int(sum(v[1] > 0 for v in per_table.values())),
            mask_auroc=float(np.mean([u['recipes'][k]['holdout']['mask_auroc'] for u in units])),
            wall_time=float(np.mean([u['recipes'][k]['log']['wall_time'] for u in units])),
            best_step=float(np.mean([u['recipes'][k]['log']['best_step'] for u in units]))))
    md2 = ['| recipe | median over tables of (new − raw), full | median of (new − old), full '
           '| tables beating raw | tables beating old | mask AUROC | best step | wall s |', '|' + '---|' * 8]
    for r in sorted(recipe_rows, key=lambda r: -r['median_minus_raw_full']):
        md2.append(f"| {r['recipe']} | {r['median_minus_raw_full'] * 100:+.1f} | {r['median_minus_old_full'] * 100:+.1f} "
                   f"| {r['tables_beating_raw']}/{len(by_table)} | {r['tables_beating_old']}/{len(by_table)} "
                   f"| {r['mask_auroc']:.3f} | {r['best_step']:.0f} | {r['wall_time']:.1f} |")
    summary = dict(selection=sel, tables=rows, recipes=recipe_rows)
    (Path(out) / 'stage1' / 'summary.json').write_text(json.dumps(summary, indent=1))
    text = '\n'.join(md) + '\n\n' + '\n'.join(md2) + '\n'
    (Path(out) / 'stage1' / 'tables.md').write_text(text)
    return summary, text


COMPARISONS = ('anchor', 'duplicate', 'independent', 'wide')


def analyze_stage2(out=OUT):
    units = _load(out, 'stage2')
    by_table = {}
    for u in units:
        by_table.setdefault(u['table'], []).append(u)
    rows = []
    for table in TABLES:
        us = sorted(by_table.get(table, []), key=lambda u: u['seed'])
        if not us:
            continue
        for m in bank_sizes():
            for name in STAGE2['objectives']:
                for b in ('full', 'l64'):
                    s = lambda k: np.array([u['scores'][k][b] for u in us])  # noqa: E731
                    h = s(f'{name}_{m}')
                    row = dict(table=table, members=m, objective=name, budget=b, seeds=len(us),
                               task=us[0]['task'], hnc=float(h.mean()), anchor=float(s('anchor').mean()),
                               raw=float(s('raw').mean()), raw_anchor=float(s('raw+anchor').mean()))
                    for c in COMPARISONS:
                        k = 'anchor' if c == 'anchor' else f'{c}_{m}'
                        row[f'minus_{c}'] = ci95(h - s(k))
                    row['independent_minus_anchor'] = ci95(s(f'independent_{m}') - s('anchor'))
                    row['duplicate_minus_anchor'] = ci95(s(f'duplicate_{m}') - s('anchor'))
                    logs = [lg for u in us for lg in u['members'][name][:m]]
                    row['heldout_drift_max'] = float(max(lg['heldout_teacher_mse'] for lg in logs))
                    row['novelty_in'] = float(np.mean([lg['novelty_in_sample'] for lg in logs]))
                    row['novelty_out'] = float(np.mean([lg['novelty_out_of_sample'] for lg in logs]))
                    row['accepted'] = int(sum(lg['accepted_steps'] for lg in logs))
                    row['total_steps'] = len(logs) * STAGE2['steps']
                    row['cg_residual'] = float(np.mean([lg['mean_cg_relative_residual'] for lg in logs]))
                    rows.append(row)
    # Pooled over tables: mean of per-table seed means, sign counts.
    pooled = []
    for m in bank_sizes():
        for name in STAGE2['objectives']:
            for b in ('full', 'l64'):
                sel = [r for r in rows if r['members'] == m and r['objective'] == name and r['budget'] == b]
                entry = dict(members=m, objective=name, budget=b)
                for c in COMPARISONS:
                    vals = np.array([r[f'minus_{c}'][0] for r in sel])
                    lo = sum(r[f'minus_{c}'][0] - r[f'minus_{c}'][1] > 0 for r in sel)
                    hi = sum(r[f'minus_{c}'][0] + r[f'minus_{c}'][1] < 0 for r in sel)
                    entry[c] = dict(mean=float(vals.mean()), ci=ci95(vals), wins=int(lo), losses=int(hi),
                                    tables=len(sel))
                pooled.append(entry)
    # Cost: HNC member wall time over independent member wall time, per table.
    cost = []
    for table in TABLES:
        us = by_table.get(table, [])
        if not us:
            continue
        ind = np.mean([w for u in us for w in u['times']['independent']])
        entry = dict(table=table, anchor_s=float(np.mean([u['times']['anchor'] for u in us])),
                     independent_member_s=float(ind),
                     best_step=float(np.mean([u['anchor_log']['best_step'] for u in us])),
                     parameters=us[0]['parameters'])
        for name in STAGE2['objectives']:
            h = np.mean([lg['wall_time'] for u in us for lg in u['members'][name]])
            entry[f'{name}_member_s'] = float(h)
            entry[f'{name}_ratio'] = float(h / ind)
        cost.append(entry)
    # Roughly cost-matched: an HNC bank of 4 members (each about 0.4 to 1.1 of an independent
    # pretraining run) against an independent ensemble of 2.
    matched = []
    if STAGE2['members'] == 4:
        for name in STAGE2['objectives']:
            for b in ('full', 'l64'):
                per = []
                for table in TABLES:
                    us = by_table.get(table, [])
                    if us:
                        d = [u['scores'][f'{name}_4'][b] - u['scores']['independent_2'][b] for u in us]
                        per.append(dict(table=table, diff=ci95(d)))
                vals = np.array([p['diff'][0] for p in per])
                matched.append(dict(objective=name, budget=b, tables=per, pooled=ci95(vals),
                                    wins=int(sum(p['diff'][0] - p['diff'][1] > 0 for p in per)),
                                    losses=int(sum(p['diff'][0] + p['diff'][1] < 0 for p in per))))
    summary = dict(stage2=dict(STAGE2), rows=rows, pooled=pooled, cost=cost, cost_matched=matched)
    (Path(out) / 'stage2' / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary, stage2_markdown(summary)


def stage2_markdown(summary):
    md = []
    for b in ('full', 'l64'):
        md += [f'\n### Paired differences, {b} labels (points; accuracy or R² × 100, mean ± 95% interval over 5 seeds)\n',
               '| table | m | objective | HNC | − anchor | − duplicated | − independent | − wider '
               '| indep. − anchor | max held-out drift | novelty in / out | accepted |',
               '|' + '---|' * 12]
        for r in summary['rows']:
            if r['budget'] != b:
                continue
            md.append(f"| {r['table']} | {r['members']} | {r['objective']} | {r['hnc']:.3f} "
                      f"| {fmt(r['minus_anchor'])} | {fmt(r['minus_duplicate'])} | {fmt(r['minus_independent'])} "
                      f"| {fmt(r['minus_wide'])} | {fmt(r['independent_minus_anchor'])} "
                      f"| {r['heldout_drift_max']:.1e} | {r['novelty_in']:.3f} / {r['novelty_out']:.3f} "
                      f"| {r['accepted']}/{r['total_steps']} |")
    md += ['\n### Pooled over the 10 tables (mean of per-table differences, points; tables with interval above / below zero)\n',
           '| m | objective | labels | − anchor | − duplicated | − independent | − wider |', '|' + '---|' * 7]
    for p in summary['pooled']:
        cells = [f"{fmt(p[c]['ci'])} ({p[c]['wins']}↑ {p[c]['losses']}↓)" for c in COMPARISONS]
        md.append(f"| {p['members']} | {p['objective']} | {p['budget']} | " + ' | '.join(cells) + ' |')
    if summary.get('cost_matched'):
        md += ['\n### Roughly cost-matched: HNC bank of 4 minus independent ensemble of 2 (points)\n',
               '| objective | labels | ' + ' | '.join(p['table'] for p in summary['cost_matched'][0]['tables'])
               + ' | pooled (↑/↓) |', '|' + '---|' * (len(summary['cost_matched'][0]['tables']) + 3)]
        for c in summary['cost_matched']:
            md.append(f"| {c['objective']} | {c['budget']} | " + ' | '.join(fmt(p['diff']) for p in c['tables'])
                      + f" | {fmt(c['pooled'])} ({c['wins']}↑ {c['losses']}↓) |")
    md += ['\n### Cost (mean wall seconds, one CPU thread)\n',
           '| table | parameters | anchor s (best step) | independent member s | residual member s (ratio) '
           '| logdet member s (ratio) |', '|' + '---|' * 6]
    for c in summary['cost']:
        md.append(f"| {c['table']} | {c['parameters']} | {c['anchor_s']:.1f} ({c['best_step']:.0f}) "
                  f"| {c['independent_member_s']:.1f} | {c['residual_member_s']:.1f} ({c['residual_ratio']:.2f}) "
                  f"| {c['logdet_member_s']:.1f} ({c['logdet_ratio']:.2f}) |")
    return '\n'.join(md) + '\n'


# ------------------------------------------------------------------ CLI

def _run(fn, jobs, workers):
    if workers > 1:
        with Pool(workers, maxtasksperchild=1) as pool:
            for p in pool.imap_unordered(fn, jobs):
                print(p, flush=True)
    else:
        for j in jobs:
            print(fn(j), flush=True)


# Rough per-table cost order so the longest units start first.
COST_ORDER = ('adult', 'diamonds', 'california-housing', 'synthetic', 'abalone', 'digits',
              'breast-cancer', 'diabetes', 'penguins', 'wine')


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['stage1', 'select', 'reprobe', 'stage2', 'analyze'])
    p.add_argument('--tables', nargs='*', default=list(TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    args = p.parse_args()
    tables = sorted(args.tables, key=lambda t: COST_ORDER.index(t) if t in COST_ORDER else 99)
    if args.command == 'stage1':
        _run(stage1_unit, [(t, s, args.out) for t in tables for s in args.seeds], args.workers)
    elif args.command == 'select':
        print(json.dumps({k: v['recipe'] for k, v in select_recipes(args.out).items()}, indent=1))
    elif args.command == 'reprobe':
        recipes = json.loads((Path(args.out) / 'stage1' / 'selection.json').read_text())
        reg = [t for t in tables if load_task(t, 0)['task'] == 'regression']
        _run(stage1_reprobe_unit, [(t, s, recipes, args.out) for t in reg for s in args.seeds], args.workers)
    elif args.command == 'stage2':
        recipes = json.loads((Path(args.out) / 'stage1' / 'selection.json').read_text())
        _run(stage2_unit, [(t, s, recipes, args.out) for t in tables for s in args.seeds], args.workers)
    else:
        if (Path(args.out) / 'stage1' / 'raw').exists():
            print(analyze_stage1(args.out)[1])
        if (Path(args.out) / 'stage2' / 'raw').exists():
            print(analyze_stage2(args.out)[1])


if __name__ == '__main__':
    main()
