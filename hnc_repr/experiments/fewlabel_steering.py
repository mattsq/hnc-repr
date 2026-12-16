"""Round 4, direction 1: few-label readout steering on real tables.

K2 showed that steering a representation towards a linear readout of a target,
by null-space continuation that preserves the source function, lifts that
target's probe score sharply in a synthetic world. This driver asks whether
the same move is a useful *few-label adaptation* of a real-table SSL anchor:
given L labelled rows (L = 16, 32, 64, 128), steer K3's wide VIME anchor
towards a leave-one-out ridge readout of those labels while keeping its VIME
outputs fixed, then probe the steered representation with the same L labels.

Compared, at the same labels and on the same paired test rows:

* the anchor's last tap (the steered layer), each earlier tap and all taps;
* raw features and raw + anchor;
* an MLP probe on the frozen anchor (last tap and all taps);
* LP-FT fine-tuning of the whole encoder with the L labels, with and without
  a distillation penalty that keeps the VIME outputs (the soft counterpart of
  the hard null-space constraint);
* independent VIME ensembles (anchor + 1, 2, 3 independently pretrained
  anchors; label-free) and a matched-compute choice among them;
* a random-direction walk of similar drift (does the label direction matter?).

Source-function preservation (held-out VIME output drift and reconstruction
loss) is reported for every model that changes the encoder.

Usage:
    python -m hnc_repr.experiments.fewlabel_steering anchors --workers 4
    python -m hnc_repr.experiments.fewlabel_steering run --workers 4
    python -m hnc_repr.experiments.fewlabel_steering analyze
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

from ..core import continuation_step
from ..evaluation import tuned_probe
from ..fewlabel import (class_covering_subset, finetune, finetuned_score, label_targets,
                        loo_ridge_score, mlp_probe)
from ..ssl_anchors import SSLConfig, SSLEncoder, affine_r2, preserved_rows, pretrain_ssl
from ..tabular import corrupt, functional_model
from .ssl_anchors import pretrain_config
from .strong_anchor import ci95, fmt, load_task, tuned_ridge

OUT = Path('results/r4_fewlabel_steering')
RUNS = Path('runs/r4_fewlabel_steering')        # git-ignored: anchor weights
TABLES = ('adult', 'california-housing', 'digits', 'abalone')
SEEDS = (0, 1, 2)
BUDGETS = (16, 32, 64, 128)
RESPLITS = 3
LR = 3e-4                     # K3's label-free VIME recipe
INDEPENDENT = 3
WALK = dict(steps=20, checkpoints=(1, 2, 5, 10, 20), steering_size=512, step_size=0.2, damping=1e-2,
            cg_steps=30, tolerance_rel=2e-2, accept='drift', random_step_size=10.0, ridge=1.0)
MAIN_STEP = 10                 # fixed in advance: K2's readout gain saturated by step 10
FT = dict(steps=100, lr=1e-4, weight_decay=1e-2, distill_weight=10.0)


# ------------------------------------------------------------------ anchors

def anchor_path(table, seed, member=0, runs=RUNS):
    return Path(runs) / f'{table}_s{seed}_m{member}.pt'


def anchors_unit(args):
    """Pretrain the anchor (member 0) and ``INDEPENDENT`` independent anchors; save weights and times."""
    table, seed, runs = args
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    pool = task['x'][task['parts'][0]]
    meta_path = Path(runs) / f'{table}_s{seed}_meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for m in range(INDEPENDENT + 1):
        p = anchor_path(table, seed, m, runs)
        if p.exists():
            continue
        model, log = pretrain_ssl(pool, SSLConfig(objective='vime'), pretrain_config(seed + (100 + m if m else 0), LR))
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), p)
        meta[f'm{m}'] = dict(wall_time=log['wall_time'], best_step=log['best_step'], val=log['val'])
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f'anchor {table} s{seed} m{m} {log["wall_time"]:.0f}s best={log["best_step"]}', flush=True)
    return str(meta_path)


def load_anchor(table, seed, member, columns, runs=RUNS):
    model = SSLEncoder(columns, SSLConfig(objective='vime'))
    model.load_state_dict(torch.load(anchor_path(table, seed, member, runs)))
    return model.eval()


# ------------------------------------------------------------------ probes

def linear_score(train_blocks, test_blocks, y_tr, y_te, classification, seed):
    if classification:
        return tuned_probe(train_blocks, test_blocks, y_tr, y_te, seed=seed)['accuracy']
    return tuned_ridge(train_blocks, test_blocks, y_tr, y_te, clip=True)['r2']


def probe_splits(y, seed, budgets, resplits, classification):
    """Paired 50/50 resplits of the probe pool; per budget a class-covering labelled subset of the train half."""
    out = []
    for r in range(resplits):
        rng = np.random.default_rng(seed * 1000 + r + 7)
        p = rng.permutation(len(y))
        train, test = p[:len(y) // 2], p[len(y) // 2:]
        labelled = {}
        for b in budgets:
            sub = class_covering_subset(y[train], b, np.random.default_rng(seed * 1000 + r * 10 + b),
                                        classification)
            labelled[b] = train[sub]
        out.append((test, labelled))
    return out


@torch.no_grad()
def ssl_preservation(run, theta, hx, hold_teacher, out_var, hold_clean, hold_corrupt, hold_mask):
    """Held-out VIME output drift (relative MSE) and the VIME loss on corrupted held-out rows."""
    pred = run(theta, hx)[0]
    out = run(theta, hold_corrupt)[0]
    recon, logits = out.chunk(2, dim=1)
    return dict(output_mse_rel=float((pred - hold_teacher).square().mean() / out_var),
                recon_mse=float((recon - hold_clean).square().mean()),
                mask_bce=float(torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, hold_mask.float())))


# ------------------------------------------------------------------ one unit

def walk(run, t0, rows, teacher, objective, generator, tolerance, step_size, checkpoints):
    t, saved, log = t0.clone(), {}, []
    output = lambda v: run(v, rows)[0]  # noqa: E731
    for s in range(1, WALK['steps'] + 1):
        t, info = continuation_step(t, output, teacher, objective, damping=WALK['damping'],
                                    step_size=step_size, cg_steps=WALK['cg_steps'],
                                    tolerance=tolerance, generator=generator, accept=WALK['accept'])
        log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size', 'cg_relative_residual')})
        if s in checkpoints:
            saved[s] = t.clone()
    return saved, log


def unit(args):
    """One (table, seed, budget): every method on ``RESPLITS`` paired resplits."""
    table, seed, budget, out, runs = args
    path = Path(out) / 'raw' / f'{table}_s{seed}_l{budget}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    classification = task['task'] == 'classification'
    pidx = np.concatenate([parts[3], parts[4]])
    px, py = x[pidx], task['y'][pidx]
    pool = x[parts[0]]
    anchor = load_anchor(table, seed, 0, x.shape[1], runs)
    ssl, width = anchor.cfg, anchor.cfg.width
    last = slice((ssl.blocks - 1) * width, ssl.blocks * width)
    taps_idx = [slice(k * width, (k + 1) * width) for k in range(ssl.blocks)]
    meta = json.loads((Path(runs) / f'{table}_s{seed}_meta.json').read_text())
    pretrain_time = meta['m0']['wall_time']

    # Preserved function (as K3): VIME outputs on 512 steering rows and a frozen corrupted copy.
    gen = torch.Generator().manual_seed(seed + 42)
    steer, hold = x[parts[1]][:WALK['steering_size']], x[parts[2]]
    sx, hx = preserved_rows(steer, pool, ssl, gen), preserved_rows(hold, pool, ssl, gen)
    hgen = torch.Generator().manual_seed(seed + 4242)
    hold_corrupt, hold_mask = corrupt(hold, pool, ssl.corruption, hgen)
    t0, run = functional_model(anchor)
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
        out_var = float(hold_teacher.var(0).mean())
        z_anchor = run(t0, px)[1].numpy()
        z_hold0 = run(t0, hold)[1][:, last].numpy()
    tolerance = WALK['tolerance_rel'] * out_var
    pres = lambda th: ssl_preservation(run, th, hx, hold_teacher, out_var, hold, hold_corrupt, hold_mask)  # noqa: E731
    with torch.no_grad():
        ind = [load_anchor(table, seed, m, x.shape[1], runs)(px)[1].numpy() for m in range(1, INDEPENDENT + 1)]
    raw = px.numpy()
    result = dict(table=table, seed=seed, budget=budget, task=task['task'], classification=classification,
                  probe_pool=int(len(py)), walk=dict(WALK, checkpoints=list(WALK['checkpoints'])), ft=FT,
                  tolerance=tolerance, output_variance=out_var, parameters=int(t0.numel()),
                  pretrain_time=pretrain_time,
                  independent_time=[meta[f'm{m}']['wall_time'] for m in range(1, INDEPENDENT + 1)],
                  anchor_preservation=pres(t0), resplits=[])
    for r, (test, labelled_by_budget) in enumerate(probe_splits(py, seed, [budget], RESPLITS, classification)):
        lab = labelled_by_budget[budget]
        y_tr, y_te = py[lab], py[test]
        scores, diag, times = {}, {}, {'probes': 0.0}

        def sc(blocks):
            start = time.perf_counter()
            v = linear_score([b[lab] for b in blocks], [b[test] for b in blocks], y_tr, y_te,
                             classification, seed)
            times['probes'] += time.perf_counter() - start
            return v
        a_last = z_anchor[:, last]
        scores['raw'] = sc([raw])
        for k, s in enumerate(taps_idx):
            scores[f'anchor_tap{k + 1}'] = sc([z_anchor[:, s]])
        scores['anchor_all'] = sc([z_anchor])
        scores['raw+anchor'] = sc([raw, a_last])
        for k in range(1, INDEPENDENT + 1):
            scores[f'independent_{k}'] = sc([a_last] + [f[:, last] for f in ind[:k]])
        start = time.perf_counter()
        scores['mlp_anchor'] = mlp_probe(a_last[lab], a_last[test], y_tr, y_te, classification, seed=seed)
        scores['mlp_anchor_all'] = mlp_probe(z_anchor[lab], z_anchor[test], y_tr, y_te, classification,
                                             seed=seed)
        times['mlp'] = time.perf_counter() - start

        # Few-label readout steering: maximise the LOO ridge R² of the L labels from the last tap.
        xl = px[torch.as_tensor(lab)]
        t_lab = label_targets(y_tr, classification)
        objective = lambda th: loo_ridge_score(run(th, xl)[1][:, last], t_lab, WALK['ridge'])  # noqa: E731
        wgen = torch.Generator().manual_seed(seed * 100 + r)
        start = time.perf_counter()
        saved, log = walk(run, t0, sx, teacher, objective, wgen, tolerance, WALK['step_size'],
                          WALK['checkpoints'])
        times['steer'] = time.perf_counter() - start
        diag['steer_log'] = log
        with torch.no_grad():
            diag['loo_anchor'] = float(objective(t0))
            for s, th in saved.items():
                z = run(th, px)[1].numpy()
                zh = run(th, hold)[1][:, last].numpy()
                scores[f'steer{s}'] = sc([z[:, last]])
                d = pres(th)
                d['loo_labelled'] = float(objective(th))
                d['affine_r2_last'] = affine_r2(np.concatenate([z[:, last], zh]),
                                                np.concatenate([a_last, z_hold0]),
                                                np.arange(len(a_last)), np.arange(len(a_last), len(a_last) + len(zh)))
                diag[f'steer{s}'] = d
            final = MAIN_STEP if MAIN_STEP in saved else max(saved)
            z = run(saved[final], px)[1].numpy()
            scores['steer_all'] = sc([z])
            scores['anchor+steer'] = sc([a_last, z[:, last]])
            scores['raw+steer'] = sc([raw, z[:, last]])
            scores['mlp_steer'] = mlp_probe(z[lab][:, last], z[test][:, last], y_tr, y_te, classification,
                                            seed=seed)

        # Random-direction walk of similar drift (no labels).
        start = time.perf_counter()
        rsaved, rlog = walk(run, t0, sx, teacher, None, torch.Generator().manual_seed(seed * 100 + r + 50),
                            tolerance, WALK['random_step_size'], (WALK['steps'],))
        times['random_walk'] = time.perf_counter() - start
        diag['random_log'] = rlog
        th = rsaved[WALK['steps']]
        with torch.no_grad():
            z = run(th, px)[1].numpy()
            scores['random_walk'] = sc([z[:, last]])
            diag['random_walk'] = pres(th)
            diag['random_walk']['loo_labelled'] = float(objective(th))

        # LP-FT with and without distillation of the VIME outputs on the steering rows.
        for name, w in (('finetune', 0.0), ('finetune_distill', FT['distill_weight'])):
            start = time.perf_counter()
            ftm = finetune(anchor, xl, y_tr, classification, tap=last, steps=FT['steps'], lr=FT['lr'],
                           weight_decay=FT['weight_decay'], distill_rows=sx, distill_weight=w, seed=seed + r)
            times[name] = time.perf_counter() - start
            scores[name] = finetuned_score(ftm, px[torch.as_tensor(test)], y_te, classification)
            with torch.no_grad():
                zf = ftm.encoder(px)[1][:, last].numpy()
            scores[f'{name}_probe'] = sc([zf])
            tf, _ = functional_model(ftm.encoder)
            diag[name] = pres(tf)
        result['resplits'].append(dict(scores=scores, diag=diag, times=times))
        print(f'{table} s{seed} l{budget} r{r}: anchor={scores["anchor_tap4"]:.3f} '
              f'steer={scores[f"steer{max(saved)}"]:.3f} ft={scores["finetune"]:.3f} '
              f'ftd={scores["finetune_distill"]:.3f} rw={scores["random_walk"]:.3f} '
              f'drift={diag[f"steer{max(saved)}"]["output_mse_rel"]:.4f} steer {times["steer"]:.0f}s', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


# ------------------------------------------------------------------ label-split early stopping

SPLIT_CHECKPOINTS = (0, 1, 2, 5, 10, 20)


def holdout_readout(z_fit, z_val, y_fit, y_val, classification, ridge=1.0):
    """Ridge readout fitted on ``z_fit`` and scored on ``z_val``: accuracy (classes) or R².

    Features are standardised on the fit rows; the penalty is ``ridge`` times
    the number of fit rows, as in ``loo_ridge_score``. Used only to choose a
    stopping step from labels the walk did not see.
    """
    mu, sd = z_fit.mean(0), z_fit.std(0) + 1e-6
    a, b = (z_fit - mu) / sd, (z_val - mu) / sd
    t = label_targets(y_fit, classification).numpy().astype(np.float64)
    classes = np.unique(y_fit)
    w = np.linalg.solve(a.T @ a + ridge * len(a) * np.eye(a.shape[1]), a.T @ t)
    pred = b @ w
    if classification:
        return float(np.mean(classes[pred.argmax(1)] == np.asarray(y_val)))
    y_fit = np.asarray(y_fit, dtype=float)
    yhat = pred[:, 0] * (y_fit.std() or 1.0) + y_fit.mean()
    y_val = np.asarray(y_val, dtype=float)
    return float(1 - np.sum((y_val - yhat) ** 2) / max(np.sum((y_val - y_val.mean()) ** 2), 1e-12))


def split_unit(args):
    """Steer on half of the L labels; choose the step (0 = anchor) by a readout of the other half.

    The final probe of the chosen member uses all L labels, as every other
    method does. Same anchors, preserved rows, resplits and solver as ``unit``.
    """
    table, seed, budget, out, runs = args
    path = Path(out) / 'split' / f'{table}_s{seed}_l{budget}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    classification = task['task'] == 'classification'
    pidx = np.concatenate([parts[3], parts[4]])
    px, py = x[pidx], task['y'][pidx]
    pool = x[parts[0]]
    anchor = load_anchor(table, seed, 0, x.shape[1], runs)
    ssl, width = anchor.cfg, anchor.cfg.width
    last = slice((ssl.blocks - 1) * width, ssl.blocks * width)
    gen = torch.Generator().manual_seed(seed + 42)
    steer = x[parts[1]][:WALK['steering_size']]
    sx = preserved_rows(steer, pool, ssl, gen)
    t0, run = functional_model(anchor)
    with torch.no_grad():
        teacher = run(t0, sx)[0]
        hx = preserved_rows(x[parts[2]], pool, ssl, gen)
        out_var = float(run(t0, hx)[0].var(0).mean())
    tolerance = WALK['tolerance_rel'] * out_var
    result = dict(table=table, seed=seed, budget=budget, classification=classification,
                  checkpoints=list(SPLIT_CHECKPOINTS), resplits=[])
    for r, (test, labelled_by_budget) in enumerate(probe_splits(py, seed, [budget], RESPLITS, classification)):
        lab = labelled_by_budget[budget]
        y_tr, y_te = py[lab], py[test]
        # Split the labelled rows in two halves (class-covering where possible).
        rng = np.random.default_rng(seed * 1000 + r * 10 + budget + 5)
        try:
            half_a = class_covering_subset(y_tr, len(lab) // 2, rng, classification)
        except ValueError:
            half_a = np.sort(rng.choice(len(lab), len(lab) // 2, replace=False))
        half_b = np.setdiff1d(np.arange(len(lab)), half_a)
        xa = px[torch.as_tensor(lab[half_a])]
        t_a = label_targets(y_tr[half_a], classification)
        objective = lambda th: loo_ridge_score(run(th, xa)[1][:, last], t_a, WALK['ridge'])  # noqa: E731
        start = time.perf_counter()
        saved, _ = walk(run, t0, sx, teacher, objective, torch.Generator().manual_seed(seed * 100 + r),
                        tolerance, WALK['step_size'], SPLIT_CHECKPOINTS)
        wall = time.perf_counter() - start
        saved[0] = t0
        val, test_scores = {}, {}
        with torch.no_grad():
            for s in SPLIT_CHECKPOINTS:
                z = run(saved[s], px)[1][:, last].numpy()
                val[s] = holdout_readout(z[lab[half_a]], z[lab[half_b]], y_tr[half_a], y_tr[half_b],
                                         classification)
                test_scores[s] = linear_score([z[lab]], [z[test]], y_tr, y_te, classification, seed)
        # Ties go to the earlier step (closer to the anchor).
        chosen = max(SPLIT_CHECKPOINTS, key=lambda s: (val[s], -s))
        result['resplits'].append(dict(validation={str(k): v for k, v in val.items()},
                                       test={str(k): v for k, v in test_scores.items()},
                                       chosen=chosen, chosen_score=test_scores[chosen], walk_time=wall))
        print(f'split {table} s{seed} l{budget} r{r}: anchor={test_scores[0]:.3f} chosen=step{chosen} '
              f'{test_scores[chosen]:.3f}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


# ------------------------------------------------------------------ analysis

REFERENCES = ('anchor_tap4', 'anchor_tap1', 'anchor_tap2', 'anchor_tap3', 'anchor_all', 'raw',
              'raw+anchor', 'mlp_anchor', 'mlp_anchor_all', 'finetune', 'finetune_distill',
              'independent_1', 'independent_3', 'independent_matched', 'random_walk')
METHODS = ('raw', 'anchor_tap1', 'anchor_tap2', 'anchor_tap3', 'anchor_tap4', 'anchor_all', 'raw+anchor',
           'mlp_anchor', 'mlp_anchor_all', 'independent_1', 'independent_2', 'independent_3',
           'independent_matched', 'random_walk', 'steer1', 'steer2', 'steer5', 'steer10', 'steer20',
           'steer_all', 'anchor+steer', 'raw+steer', 'mlp_steer', 'steer_split', 'steer_half10', 'finetune', 'finetune_probe',
           'finetune_distill', 'finetune_distill_probe')
PRESERVED = ('steer1', 'steer2', 'steer5', 'steer10', 'steer20', 'random_walk', 'finetune', 'finetune_distill')


def _load(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / 'raw').glob('*.json'))]


def matched_k(u):
    """Independent ensemble size whose pretraining time is closest to the main steered walk's time (1 to 3)."""
    walk_t = np.mean([r['times']['steer'] for r in u['resplits']]) * MAIN_STEP / u['walk']['steps']
    per = np.mean(u['independent_time'])
    return int(np.clip(round(walk_t / per), 1, INDEPENDENT)), float(walk_t / per)


def unit_means(u):
    """Mean score per method over the unit's resplits, with the matched-compute ensemble added."""
    k, ratio = matched_k(u)
    m = {name: float(np.mean([r['scores'][name] for r in u['resplits']])) for name in u['resplits'][0]['scores']}
    m['independent_matched'] = m[f'independent_{k}']
    if u.get('split'):
        m['steer_split'] = float(np.mean([r['chosen_score'] for r in u['split']['resplits']]))
        m['steer_half10'] = float(np.mean([r['test']['10'] for r in u['split']['resplits']]))
    return m, k, ratio


def analyze(out=OUT):
    units = _load(out)
    for u in units:
        sp = Path(out) / 'split' / f"{u['table']}_s{u['seed']}_l{u['budget']}.json"
        u['split'] = json.loads(sp.read_text()) if sp.exists() else None
    groups = {}
    for u in units:
        groups.setdefault((u['table'], u['budget']), []).append(u)
    tables = [t for t in TABLES if any(k[0] == t for k in groups)]
    budgets = sorted({k[1] for k in groups})
    summary, md = {'levels': {}, 'diffs': {}, 'preservation': {}, 'cost': {}, 'pooled': {}}, []
    md += ['## Mean score per method (accuracy or R²), mean over seeds of the mean over resplits\n']
    for table in tables:
        md += [f'\n### {table}\n', '| method | ' + ' | '.join(f'L={b}' for b in budgets) + ' |',
               '|---|' + '---|' * len(budgets)]
        for method in METHODS:
            cells = []
            for b in budgets:
                us = groups.get((table, b), [])
                vals = [unit_means(u)[0].get(method) for u in us]
                vals = [v for v in vals if v is not None]
                if vals:
                    summary['levels'].setdefault(table, {}).setdefault(str(b), {})[method] = float(np.mean(vals))
                    cells.append(f'{np.mean(vals):.3f}')
                else:
                    cells.append('—')
            md.append(f'| {method} | ' + ' | '.join(cells) + ' |')
    # Paired differences: steered member (and others) minus references.
    md += ['\n## Paired differences (steered member at 10 steps unless named), points, mean ± 95 % t-interval over seeds\n']
    for target in ('steer10', 'steer2', 'steer20', 'anchor+steer', 'steer_split', 'finetune', 'finetune_distill', 'mlp_anchor'):
        md += [f'\n### {target} minus reference\n',
               '| table | L | n | ' + ' | '.join(REFERENCES) + ' |', '|---|---|---|' + '---|' * len(REFERENCES)]
        for table in tables:
            for b in budgets:
                us = sorted(groups.get((table, b), []), key=lambda u: u['seed'])
                if not us:
                    continue
                means = [unit_means(u)[0] for u in us]
                cells = []
                for ref in REFERENCES:
                    if ref == target or any(ref not in m or target not in m for m in means):
                        cells.append('—')
                        continue
                    d = ci95(np.array([m[target] - m[ref] for m in means]))
                    summary['diffs'].setdefault(target, {}).setdefault(table, {}).setdefault(str(b), {})[ref] = d
                    cells.append(fmt(d))
                md.append(f'| {table} | {b} | {len(us)} | ' + ' | '.join(cells) + ' |')
    # Pooled over tables: mean of table means, t-interval across tables (4 tables), and per-table sign counts.
    md += ['\n## Pooled over tables: steered member minus reference, mean of table means ± 95 % t-interval '
           'across tables; tables with interval above / below zero\n',
           '| L | reference | steer10 − ref | steer2 − ref | steer_split − ref | anchor+steer − ref | finetune − ref |', '|---|---|---|---|---|---|---|']
    for b in budgets:
        for ref in REFERENCES:
            cells = []
            for target in ('steer10', 'steer2', 'steer_split', 'anchor+steer', 'finetune'):
                vals = [summary['diffs'].get(target, {}).get(t, {}).get(str(b), {}).get(ref) for t in tables]
                vals = [v for v in vals if v is not None]
                if len(vals) < 2:
                    cells.append('—')
                    continue
                mm, hh = ci95([v[0] for v in vals])
                up = sum(v[0] - v[1] > 0 for v in vals)
                down = sum(v[0] + v[1] < 0 for v in vals)
                summary['pooled'].setdefault(str(b), {}).setdefault(ref, {})[target] = dict(
                    mean=mm, half_width=hh, above=up, below=down, tables=len(vals))
                cells.append(f'{fmt((mm, hh))} ({up}↑ {down}↓ of {len(vals)})')
            md.append(f'| {b} | {ref} | ' + ' | '.join(cells) + ' |')
    # Label-split early stopping: which step was chosen.
    if any(u['split'] for u in units):
        md += ['\n## Label-split early stopping: share of resplits choosing each step (0 = anchor)\n',
               '| table | L | ' + ' | '.join(f'step {c}' for c in SPLIT_CHECKPOINTS) + ' |',
               '|---|---|' + '---|' * len(SPLIT_CHECKPOINTS)]
        for table in tables:
            for b in budgets:
                rs = [r for u in groups.get((table, b), []) if u['split'] for r in u['split']['resplits']]
                if not rs:
                    continue
                share = {c: float(np.mean([r['chosen'] == c for r in rs])) for c in SPLIT_CHECKPOINTS}
                summary.setdefault('split_choice', {}).setdefault(table, {})[str(b)] = share
                md.append(f'| {table} | {b} | ' + ' | '.join(f'{share[c]:.2f}' for c in SPLIT_CHECKPOINTS) + ' |')
    # Preservation and cost.
    md += ['\n## Source-function preservation (held-out VIME output MSE / output variance; VIME loss on '
           'corrupted held-out rows relative to the anchor) and in-sample LOO readout of the labelled rows\n',
           '| table | L | model | output MSE rel | recon MSE / anchor | mask BCE / anchor | LOO R² labelled '
           '(anchor → model) | affine R² last tap |', '|---|---|---|---|---|---|---|---|']
    for table in tables:
        for b in budgets:
            us = groups.get((table, b), [])
            if not us:
                continue
            for model in PRESERVED:
                rs = [(u, r) for u in us for r in u['resplits']]
                g = lambda f: float(np.mean([f(u, r) for u, r in rs]))  # noqa: E731
                d = dict(output_mse_rel=g(lambda u, r: r['diag'][model]['output_mse_rel']),
                         recon_ratio=g(lambda u, r: r['diag'][model]['recon_mse'] / u['anchor_preservation']['recon_mse']),
                         mask_ratio=g(lambda u, r: r['diag'][model]['mask_bce'] / u['anchor_preservation']['mask_bce']))
                loo = (g(lambda u, r: r['diag']['loo_anchor']),
                       g(lambda u, r: r['diag'][model]['loo_labelled'])) if 'loo_labelled' in rs[0][1]['diag'][model] else None
                aff = g(lambda u, r: r['diag'][model]['affine_r2_last']) if 'affine_r2_last' in rs[0][1]['diag'][model] else None
                d['loo'], d['affine_r2_last'] = loo, aff
                summary['preservation'].setdefault(table, {}).setdefault(str(b), {})[model] = d
                md.append(f'| {table} | {b} | {model} | {d["output_mse_rel"]:.4f} | {d["recon_ratio"]:.3f} | '
                          f'{d["mask_ratio"]:.3f} | ' + (f'{loo[0]:.2f} → {loo[1]:.2f}' if loo else '—') + ' | '
                          + (f'{aff:.3f}' if aff is not None else '—') + ' |')
    md += ['\n## Cost per (table): seconds on one core, mean over units\n',
           '| table | anchor pretrain | independent pretrain | steered walk (20 steps) | random walk | LP-FT | '
           'LP-FT + distill | MLP probes | walk / independent | matched ensemble size |', '|' + '---|' * 10]
    for table in tables:
        us = [u for (t, _), v in groups.items() if t == table for u in v]
        rs = [r for u in us for r in u['resplits']]
        g = lambda k: float(np.mean([r['times'][k] for r in rs]))  # noqa: E731
        ks = [matched_k(u) for u in us]
        c = dict(pretrain=float(np.mean([u['pretrain_time'] for u in us])),
                 independent=float(np.mean([np.mean(u['independent_time']) for u in us])),
                 steer=g('steer'), random_walk=g('random_walk'), finetune=g('finetune'),
                 finetune_distill=g('finetune_distill'), mlp=g('mlp'),
                 ratio=float(np.mean([k[1] for k in ks])), matched_k=float(np.mean([k[0] for k in ks])))
        summary['cost'][table] = c
        md.append(f'| {table} | {c["pretrain"]:.0f} | {c["independent"]:.0f} | {c["steer"]:.0f} | '
                  f'{c["random_walk"]:.0f} | {c["finetune"]:.1f} | {c["finetune_distill"]:.1f} | {c["mlp"]:.1f} | '
                  f'{c["ratio"]:.2f} | {c["matched_k"]:.1f} |')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    (Path(out) / 'tables.md').write_text('\n'.join(md) + '\n')
    return summary


# ------------------------------------------------------------------ CLI

def run_parallel(fn, units, workers):
    if workers <= 1:
        return [fn(u) for u in units]
    with Pool(workers, maxtasksperchild=1) as pool:
        return list(pool.imap_unordered(fn, units))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['anchors', 'run', 'split', 'analyze'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--runs', default=str(RUNS))
    p.add_argument('--tables', nargs='*', default=list(TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=list(SEEDS))
    p.add_argument('--budgets', nargs='*', type=int, default=list(BUDGETS))
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.command == 'anchors':
        run_parallel(anchors_unit, [(t, s, a.runs) for s in a.seeds for t in a.tables], a.workers)
    elif a.command == 'run':
        # Largest budgets first per table so the slowest units start early.
        units = [(t, s, b, a.out, a.runs) for b in sorted(a.budgets, reverse=True) for s in a.seeds
                 for t in a.tables]
        run_parallel(unit, units, a.workers)
    elif a.command == 'split':
        units = [(t, s, b, a.out, a.runs) for b in sorted(a.budgets, reverse=True) for s in a.seeds
                 for t in a.tables]
        run_parallel(split_unit, units, a.workers)
    else:
        analyze(a.out)
        print((Path(a.out) / 'tables.md').read_text())


if __name__ == '__main__':
    main()
