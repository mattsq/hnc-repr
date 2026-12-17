"""T2 driver: episodic few-shot pretraining of an adapter on the frozen R6 anchor.

Stages (weights in runs/r6_latent_reuse/nets, shared with R6; numbers in
results/r7_episodic):

    python -m hnc_repr.experiments.episodic_adapter anchor   --world centre --seed 0
    python -m hnc_repr.experiments.episodic_adapter run      --world centre --seed 0 --rep 16
    python -m hnc_repr.experiments.episodic_adapter finetune --world centre --seed 0 --rep 16
    python -m hnc_repr.experiments.episodic_adapter analyze

``anchor`` pretrains the R6 anchor (same recipe and path as
``latent_reuse nets``, anchor only). ``run`` evaluates, on the R6 protocol
(target ridge probes at 16/32/64/128 labels, 20 resplits, the same subsets as
R6), the references (anchor embedding, anchor layers, R6 bottleneck and MLP
adapter) and every episodic adapter variant in ``VARIANTS``. ``finetune``
trains the whole encoder with the episodic objective (the fallback).
``analyze`` writes summary.json and tables.md, selecting a variant per seed by
the auxiliary validation few-shot score only (target labels never select), and
adds R6's fine-tuning controls from results/r6_latent_reuse/raw.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .. import adaptation as ad
from .. import episodic as ep
from ..reuse_world import features, train_regressor
from . import latent_reuse as lr

OUT = 'results/r7_episodic'
BUDGETS = ('16', '32', '64', '128', 'full')
STEPS = 2000

# name -> (task set, train_episodic_adapter keyword arguments)
SIZES = (8, 16, 32, 64, 128)


def _v(which='aux', hidden=256, mode='mixnl', **kw):
    return which, dict(hidden=hidden, mode=mode, **kw)


VARIANTS = {
    'ep_lin_aux': _v(hidden=0, mode='base'),
    'ep_lin_aux_mixnl': _v(hidden=0),
    'ep_mlp_aux': _v(mode='base'),
    'ep_mlp_aux_mix': _v(mode='mix'),
    'ep_mlp_aux_mixnl': _v(),
    'ep_mlp_aux_mixnl_a3': _v(alphas=(3.0,)),
    'ep_mlp_aux_mixnl_a30': _v(alphas=(30.0,)),
    'ep_mlp_aux_mixnl_lr1e-3': _v(lr=1e-3),
    'ep_mlp_aux_mixnl_sup': _v(sup=0.5),
    'ep_mlp_aux_mixnl_k16': _v(support_sizes=(16,)),
    'ep_mlp_aux_mixnl_k128': _v(support_sizes=(128,)),
    'ep_mlp_auxsrc_mixnl': _v('auxsrc'),
    'ep_lin_auxsrc_mixnl': _v('auxsrc', hidden=0),
}


def anchor_path(world, seed, rep):
    return lr.net_path(world, seed, rep, 'anchor')


def stage_anchor(world, seed, rep):
    path = anchor_path(world, seed, rep)
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w, s = lr.load_world(world, seed)
    p = s['pretrain']
    model, info = train_regressor(w['x'][p], w['source'][p], rep=rep, steps=lr.PRETRAIN_STEPS,
                                  seed=seed)
    torch.save({'model': model, 'info': info}, path)
    print(world, seed, rep, info, flush=True)


def _setup(world, seed, rep):
    w, s = lr.compact(*lr.load_world(world, seed))
    anchor = torch.load(anchor_path(world, seed, rep), weights_only=False)['model']
    _, z, taps = features(anchor, w['x'])
    return w, s, anchor, z, np.concatenate(taps + [z], 1)


def _val_split(s):
    v = s['aux_val']
    return v[: len(v) // 2], v[len(v) // 2:]


def _evaluate(feat, w, s):
    """R6 target probes, full aux validation readout and aux few-shot score."""
    va, vb = _val_split(s)
    few = ep.fewshot_score(feat[va], w['aux'][va], feat[vb], w['aux'][vb], sizes=(16, 64))
    return {'target': lr._probe(feat, w, s), 'aux_val': lr._aux_readout(feat, w, s),
            'aux_few16': few[16], 'aux_few64': few[64], 'dims': int(feat.shape[1])}


def _tasks(w, s, which):
    a = s['aux']
    if which == 'aux':
        return w['aux'][a]
    return np.concatenate([w['aux'][a], w['source'][a]], 1)


def _short(e):
    t = e['target']
    return (f"t16 {t['16']:.3f} t32 {t['32']:.3f} t64 {t['64']:.3f} t128 {t['128']:.3f} "
            f"auxfew16 {e['aux_few16']:.3f} auxval {e['aux_val']:.3f}")


def stage_run(world, seed, rep, steps=STEPS, only=None):
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    path = os.path.join(OUT, 'raw', f'{world}_s{seed}_d{rep}.json')
    res = json.load(open(path)) if os.path.exists(path) else {
        'world': world, 'seed': seed, 'rep': rep, 'references': {}, 'variants': {}}
    w, s, anchor, z, h = _setup(world, seed, rep)
    refs = {'anchor': lambda: (z, {}), 'anchor_layers': lambda: (h, {})}
    for name, hidden in (('bottleneck', 0), ('adapter', 256)):
        def fit(hidden=hidden):
            adp, info = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], rep, hidden=hidden,
                                          seed=seed)
            return ad.embed(adp, h), {'seconds': info['seconds']}
        refs[name] = fit

        def white(hidden=hidden):
            # Control: the same regression adapter, embedding whitened (ZCA on aux rows).
            # Tests whether an episodic gain is only better conditioning.
            adp, _ = ad.frozen_adapter(h[s['aux']], w['aux'][s['aux']], rep, hidden=hidden,
                                       seed=seed)
            e = ad.embed(adp, h)
            ea = e[s['aux']] - e[s['aux']].mean(0)
            vals, vecs = np.linalg.eigh(ea.T @ ea / len(ea))
            return e @ vecs @ np.diag(1 / np.sqrt(vals + 1e-6 * vals.max())) @ vecs.T, {}
        refs[name + '_white'] = white
    def aux_readout():
        # Control (from T1): ridge predictions of the aux tasks from the anchor layers
        # (penalty per task by LOO on the aux rows); a 6-dim, well-regularised view.
        from sklearn.linear_model import RidgeCV
        hs = (h - h[s['aux']].mean(0)) / (h[s['aux']].std(0) + 1e-6)
        m = RidgeCV(alphas=ep.ALPHAS * hs.shape[1] / 16, alpha_per_target=True)
        return m.fit(hs[s['aux']], w['aux'][s['aux']]).predict(hs), {}
    refs['aux_readout'] = aux_readout
    for name, fn in refs.items():
        if name in res['references']:
            continue
        feat, meta = fn()
        res['references'][name] = {**meta, **_evaluate(feat, w, s)}
        print(name, _short(res['references'][name]), flush=True)
    for name, (which, kw) in VARIANTS.items():
        if name in res['variants'] or (only and name not in only):
            continue
        va, vb = _val_split(s)

        def val_fn(embed_fn, va=va, vb=vb):
            # Aux-task few-shot ridge R2 on aux validation rows (16 and 64 labels).
            few = ep.fewshot_score(embed_fn(h[va]), w['aux'][va], embed_fn(h[vb]), w['aux'][vb],
                                   sizes=(16, 64), repeats=10, seed=1)
            return (few[16] + few[64]) / 2
        model, info = ep.train_episodic_adapter(h[s['aux']], _tasks(w, s, which), rep,
                                                **{'lr': 3e-3, **kw}, steps=steps,
                                                seed=seed, log_every=steps // 10,
                                                val_fn=val_fn)
        feat = ep.embed(model, h)
        res['variants'][name] = {'seconds': info['seconds'], 'params': info['params'],
                                 'best_step': info['best_step'], 'log': info['log'],
                                 **_evaluate(feat, w, s)}
        print(name, _short(res['variants'][name]), f"{info['seconds']:.0f}s", flush=True)
        with open(path, 'w') as fh:
            json.dump(res, fh, indent=1)
    with open(path, 'w') as fh:
        json.dump(res, fh, indent=1)


FINETUNES = {
    'epft_aux_mixnl': ('aux', 'mixnl', 3e-4),
    'epft_aux_mixnl_lr1e-4': ('aux', 'mixnl', 1e-4),
}


def stage_finetune(world, seed, rep, steps=STEPS):
    """Whole-encoder episodic training (no preservation), from the anchor."""
    path = os.path.join(OUT, 'raw', f'{world}_s{seed}_d{rep}.json')
    res = json.load(open(path))
    res.setdefault('finetune', {})
    w, s = lr.compact(*lr.load_world(world, seed))
    for name, (which, mode, lr_) in FINETUNES.items():
        if name in res['finetune']:
            continue
        model = torch.load(anchor_path(world, seed, rep), weights_only=False)['model']
        with torch.no_grad():
            ref = model(w['x'][s['test']])[0]
        model, info = ep.episodic_finetune(model, w['x'][s['aux']], _tasks(w, s, which),
                                           mode=mode, lr=lr_, steps=steps, seed=seed)
        out, feat = features(model, w['x'])[:2]
        drift = ad.relative_drift(torch.as_tensor(out[s['test']]), ref, torch.ones(6))
        res['finetune'][name] = {'seconds': info['seconds'], 'drift_test': drift,
                                 **_evaluate(feat, w, s)}
        print(name, _short(res['finetune'][name]), f'drift {drift:.2e}', flush=True)
        with open(path, 'w') as fh:
            json.dump(res, fh, indent=1)


# ------------------------------------------------------------------ analysis

def r6_controls(world, seed, rep, kappa=10.0):
    """R6 fine-tuning controls for this config (from committed raw results).

    Returns best-by-aux-validation candidates of auglag (drift <= 0.03) and of
    unconstrained aux fine-tuning (no drift limit), plus joint/oracle refs.
    """
    path = os.path.join(lr.OUT, 'raw', f'{world}_s{seed}_d{rep}_k{kappa:g}.json')
    if not os.path.exists(path):
        return {}
    r = json.load(open(path))
    out = {}
    for fam, th in (('auglag', 0.03), ('distill', 0.03), ('auxft', float('inf'))):
        c = [m for m in r['candidates'] if m['method'] == fam and m['drift_val'] <= th]
        if c:
            best = max(c, key=lambda m: m['aux_val'])
            out[f'r6_{fam}' + ('' if th == float('inf') else f'_{th:g}')] = {
                'target': best['target'], 'aux_val': best['aux_val'],
                'drift_val': best['drift_val']}
    for k in ('joint', 'oracle'):
        if k in r['references']:
            out[f'r6_{k}'] = {'target': r['references'][k]['target']}
    return out


def stage_analyze():
    files = sorted(glob.glob(os.path.join(OUT, 'raw', '*.json')))
    groups = {}
    for f in files:
        r = json.load(open(f))
        groups.setdefault(f"{r['world']}_d{r['rep']}", []).append(r)
    summary, lines = {}, ['# T2 tables (generated by `episodic_adapter analyze`)', '']
    for key, runs in groups.items():
        rows = {}
        for r in runs:
            entries = {**r['references'], **r['variants'], **r.get('finetune', {}),
                       **r6_controls(r['world'], r['seed'], r['rep'])}
            if r['variants']:
                pick = max(r['variants'], key=lambda k: r['variants'][k]['aux_few16'])
                entries['ep_selected'] = {**r['variants'][pick], 'picked': pick}
            for name, e in entries.items():
                rows.setdefault(name, []).append(e)
        n = len(runs)
        summary[key] = {name: {'seeds': len(v), 'target': {b: float(np.mean(
            [e['target'][b] for e in v])) for b in BUDGETS},
            'target_seed': {b: [e['target'][b] for e in v] for b in BUDGETS},
            'aux_few16': float(np.mean([e.get('aux_few16', np.nan) for e in v])),
            'aux_val': float(np.mean([e.get('aux_val', np.nan) for e in v])),
            'picked': [e.get('picked') for e in v if e.get('picked')]}
            for name, v in rows.items()}
        lines += [f'## {key} ({n} seeds)', '',
                  'Target R2, mean over seeds (target labels never touch training or selection).'
                  ' aux few16 = aux-task ridge R2 at 16 labels on aux validation rows '
                  '(the selection score).', '',
                  '| representation | seeds | 16 | 32 | 64 | 128 | full | aux few16 | aux val |',
                  '|---|---|---|---|---|---|---|---|---|']
        for name, v in summary[key].items():
            t = v['target']
            lines.append(f"| {name} | {v['seeds']} | " + ' | '.join(
                f'{t[b]:.3f}' for b in BUDGETS) + f" | {v['aux_few16']:.3f} | {v['aux_val']:.3f} |")
        lines.append('')
        for base in ('bottleneck', 'aux_readout'):
            ref = rows.get(base)
            if not ref or 'ep_selected' not in rows:
                continue
            lines += [f'Paired differences vs {base} (mean, standard error over seeds):', '',
                      '| representation | 16 | 32 | 64 | 128 |', '|---|---|---|---|---|']
            names = ['ep_selected', 'bottleneck', 'adapter', 'aux_readout', 'anchor_layers'] + list(
                VARIANTS) + list(FINETUNES) + ['r6_auglag_0.03', 'r6_auxft', 'r6_joint']
            for name in names:
                if name == base or name not in rows or len(rows[name]) != len(ref):
                    continue
                cells = []
                for b in BUDGETS[:4]:
                    d = np.array([e['target'][b] for e in rows[name]]) - np.array(
                        [e['target'][b] for e in ref])
                    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
                    cells.append(f'{d.mean():+.3f} ({se:.3f})')
                lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    with open(os.path.join(OUT, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, 'tables.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('anchor', 'run', 'finetune', 'analyze'))
    ap.add_argument('--world', default='centre', choices=tuple(lr.WORLDS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rep', type=int, default=16)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    if a.stage == 'anchor':
        stage_anchor(a.world, a.seed, a.rep)
    elif a.stage == 'run':
        stage_run(a.world, a.seed, a.rep, a.steps, a.only)
    elif a.stage == 'finetune':
        stage_finetune(a.world, a.seed, a.rep, a.steps)
    else:
        stage_analyze()


if __name__ == '__main__':
    main()
