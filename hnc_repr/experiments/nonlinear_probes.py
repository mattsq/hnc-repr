"""Round 4: nonlinear (kernel and MLP) probes of HNC bank members.

K1 and K4 found that once affine equivalence is broken, members are mostly
nonlinear reparametrisations of the anchor (kernel R² 0.85 to 0.97), which a
linear probe cannot exploit. This driver asks whether a nonlinear probe finds
value in HNC members that linear probes miss, against the controls that
decided K3: the anchor alone, a duplicated anchor, an independent ensemble, a
drift-matched random-direction walk, a single wider anchor and the untrained
encoder of the same architecture.

``features`` (per table and seed, one process each) rebuilds K3 stage 2's
wide VIME anchor and banks with K3's settings (the stage 1 weights are not in
git; pretraining and walks are seeded), adds two long residual walks of
``LONG_STEPS`` steps, and saves the last tap (and the anchor's four taps) on
the probe pool to ``runs/r4_nonlinear_probes/features``. It also records
affine and kernel R² of every member's last tap on the anchor's.

``probe`` (per table, seed and probe family) scores every feature set with a
linear tuned probe, an RBF kernel ridge probe, an anchor-centred additive
kernel and a one-hidden-layer MLP (``hnc_repr.nonlinear_probes``), on K3's
paired splits (10 resplits, full and 64 labels).

``analyze`` writes ``results/r4_nonlinear_probes/{summary.json,tables.md}``.

Usage:
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.nonlinear_probes features --workers 4
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.nonlinear_probes probe --workers 4
    python -m hnc_repr.experiments.nonlinear_probes analyze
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

from ..objectives import residual_novelty
from ..projection_audit import kernel_r2
from ..pretraining import PretrainConfig
from ..ssl_anchors import SSLConfig, affine_r2, preserved_rows, pretrain_ssl
from ..tabular import functional_model
from .ssl_anchors import STAGE2, walk_member
from .strong_anchor import Prober, ci95 as _ci, load_task

OUT = Path('results/r4_nonlinear_probes')
FEATURES = Path('runs/r4_nonlinear_probes/features')    # git-ignored
TABLES = ('synthetic', 'adult', 'california-housing')
SEEDS = (0, 1, 2)
VIME_LR = 3e-4                  # K3 stage 1 selection (results/k3_ssl_anchors/stage1/selection.json)
MEMBERS = 4
LONG_MEMBERS, LONG_STEPS = 2, 80
PRETRAIN_STEPS = 10000
WALK_STEPS = STAGE2['steps']
# K3's california-housing walks did not converge at damping 1e-2; its re-run at 0.1 did.
DAMPING = {'california-housing': 0.1}


def _cfg(table, steps=None):
    cfg = dict(STAGE2, steps=WALK_STEPS)
    cfg['damping'] = DAMPING.get(table, STAGE2['damping'])
    if steps is not None:
        cfg['steps'] = steps
    return cfg


@torch.no_grad()
def _last_tap(model, x):
    z = model(x)[1]
    return z[:, model.tap_slices[-1]].numpy().astype(np.float32)


def features_unit(args):
    """Anchor, banks and controls for one (table, seed); saves probe-pool features."""
    table, seed, out_dir = args
    path = Path(out_dir) / f'{table}_s{seed}.npz'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    task = load_task(table, seed)
    parts, x = task['parts'], task['x']
    pool, steer, hold = x[parts[0]], x[parts[1]][:STAGE2['steering_size']], x[parts[2]]
    prober = Prober(task, seed)
    ssl = SSLConfig(objective='vime')
    start = time.perf_counter()
    anchor, _ = pretrain_ssl(pool, ssl, PretrainConfig(steps=PRETRAIN_STEPS, lr=VIME_LR, seed=seed))
    times = {'anchor': time.perf_counter() - start}
    width = ssl.width
    last = slice((ssl.blocks - 1) * width, ssl.blocks * width)
    gen = torch.Generator().manual_seed(seed + 42)
    sx, hx = preserved_rows(steer, pool, ssl, gen), preserved_rows(hold, pool, ssl, gen)
    t0, run = functional_model(anchor)
    with torch.no_grad():
        teacher, hold_teacher = run(t0, sx)[0], run(t0, hx)[0]
        out_var = float(hold_teacher.var(0).mean())
    tolerance = STAGE2['tolerance_rel'] * out_var
    feats = {f'anchor_tap{k + 1}': z.astype(np.float32)
             for k, z in enumerate(np.split(prober.features(run, t0), ssl.blocks, axis=1))}
    a4 = feats['anchor_tap4']
    logs = {}

    def bank(name, count, steps, objective_name):
        cfg = _cfg(table, steps)
        g = torch.Generator().manual_seed(seed + 42 + {'residual': 0, 'random': 1, 'long': 2}[name])
        members, out = [t0], []
        for i in range(count):
            with torch.no_grad():
                existing = torch.cat([run(t, steer)[1][:, last] for t in members], dim=1)

            def objective(t, existing=existing):
                return residual_novelty(run(t, steer)[1][:, last], existing)
            s0 = time.perf_counter()
            t, steps_log = walk_member(run, t0, sx, teacher, objective if objective_name else None, g, cfg,
                                       tolerance, STAGE2['random_step_size'] if name == 'random' else None)
            wall = time.perf_counter() - s0
            z = prober.features(run, t)[:, last].astype(np.float32)
            feats[f'{name}_m{i + 1}'] = z
            with torch.no_grad():
                drift = float((run(t, hx)[0] - hold_teacher).square().mean()) / out_var
            out.append(dict(member=i + 1, wall_time=wall, heldout_drift_rel=drift,
                            accepted=int(sum(bool(s['accepted']) for s in steps_log)), steps=len(steps_log),
                            mean_cg_relative_residual=float(np.mean([s['cg_relative_residual']
                                                                     for s in steps_log])),
                            relative_weight_distance=float((t - t0).norm() / t0.norm()),
                            **member_geometry(z, a4, seed)))
            members.append(t)
            print(f'features {table} s{seed} {name} m{i + 1} drift/var={drift:.4f} '
                  f'affR2={out[-1]["affine_r2"]:.3f} kerR2={out[-1]["kernel_r2"]:.3f} {wall:.0f}s', flush=True)
        logs[name] = out

    bank('residual', MEMBERS, None, 'residual')
    bank('random', MEMBERS, None, None)
    bank('long', LONG_MEMBERS, LONG_STEPS, 'residual')
    ind = []
    for i in range(MEMBERS):
        s0 = time.perf_counter()
        m, _ = pretrain_ssl(pool, ssl, PretrainConfig(steps=PRETRAIN_STEPS, lr=VIME_LR, seed=seed + 100 + i))
        times.setdefault('independent', []).append(time.perf_counter() - s0)
        feats[f'independent_m{i + 1}'] = z = _last_tap(m, prober.x)
        ind.append(member_geometry(z, a4, seed))
    logs['independent'] = ind
    s0 = time.perf_counter()
    wide, _ = pretrain_ssl(pool, SSLConfig(objective='vime', width=STAGE2['wide_width']),
                           PretrainConfig(steps=PRETRAIN_STEPS, lr=VIME_LR, seed=seed))
    times['wide'] = time.perf_counter() - s0
    feats['wide'] = _last_tap(wide, prober.x)
    rnd, _ = pretrain_ssl(pool, SSLConfig(objective='random'), PretrainConfig(steps=PRETRAIN_STEPS, lr=1e-3, seed=seed))
    feats['random_encoder'] = _last_tap(rnd, prober.x)
    meta = dict(table=table, seed=seed, task=task['task'], output_variance=out_var, tolerance=tolerance,
                damping=_cfg(table)['damping'], long_steps=LONG_STEPS, members=logs, times=times,
                parameters=int(t0.numel()))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(f'features {table} s{seed} done', flush=True)
    return str(path)


def member_geometry(z, anchor, seed):
    """Affine and kernel R² of member features on anchor features (probe-pool rows, out of sample)."""
    n = len(z)
    perm = np.random.default_rng(seed).permutation(n)
    fit, ev = perm[:n // 2], perm[n // 2:]
    return dict(affine_r2=affine_r2(z.astype(np.float64), anchor.astype(np.float64), fit, ev),
                kernel_r2=kernel_r2(z, anchor, seed))


# ------------------------------------------------------------------ probing

def feature_sets(f):
    """Named probe inputs (lists of blocks) from one unit's saved features."""
    a = f['anchor_tap4']
    m = lambda name, k: [f[f'{name}_m{i + 1}'] for i in range(k)]  # noqa: E731
    return {
        'raw': None,                                  # filled by the caller (needs the prober)
        'anchor': [a],
        'anchor_all': [np.concatenate([f[f'anchor_tap{k}'] for k in range(1, 5)], axis=1)],
        'duplicate_4': [a] * 5,
        'residual_4': [a] + m('residual', 4),
        'random_4': [a] + m('random', 4),
        'independent_4': [a] + m('independent', 4),
        'long_2': [a] + m('long', 2),
        'residual_2': [a] + m('residual', 2),        # same size as long_2
        'wide': [f['wide']],
        'random_encoder': [f['random_encoder']],
    }


PROBES = ('linear', 'kernel', 'kernel_anchor', 'mlp')
# The anchor-centred kernel only differs from the plain kernel for multi-block banks.
MULTI = ('duplicate_4', 'residual_4', 'random_4', 'independent_4', 'long_2', 'residual_2')


def probe_unit(args):
    table, seed, family, out = args
    path = Path(out) / 'raw' / f'{table}_s{seed}_{family}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    from .. import nonlinear_probes as nl
    task = load_task(table, seed)
    prober = Prober(task, seed)
    f = dict(np.load(FEATURES / f'{table}_s{seed}.npz'))
    sets = feature_sets(f)
    sets['raw'] = [prober.x.numpy().astype(np.float32)]
    names = MULTI if family == 'kernel_anchor' else list(sets)
    scores, times = {}, {}
    for name in names:
        s0 = time.perf_counter()
        scores[name] = score_family(prober, sets[name], family, seed, nl)
        times[name] = time.perf_counter() - s0
        print(f'probe {table} s{seed} {family} {name} {scores[name]} {times[name]:.0f}s', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(table=table, seed=seed, family=family, task=task['task'],
                                    scores=scores, times=times), indent=1))
    return str(path)


def score_family(prober, blocks, family, seed, nl):
    """Mean score per label budget over the prober's paired resplits, plus chosen hyperparameters."""
    if family == 'linear':
        return prober.score(blocks)
    out = {}
    for name, which in (('full', 0), (f'l{prober.budget}', 2)):
        vals, chosen = [], []
        for r, split in enumerate(prober.splits):
            tr, te = split[which], split[1]
            a, b = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
            ytr, yte = prober.y[tr], prober.y[te]
            if family == 'kernel':
                res = nl.kernel_probe(a, b, ytr, yte, classification=prober.classification, seed=seed + r)
            elif family == 'kernel_anchor':
                res = nl.anchor_kernel_probe(a, b, ytr, yte, classification=prober.classification, seed=seed + r)
            else:
                res = nl.mlp_probe(a, b, ytr, yte, classification=prober.classification, seed=seed + r)
            vals.append(res['score'])
            chosen.append(res['params'])
        out[name] = float(np.mean(vals))
        out[f'{name}_params'] = chosen
    return out


# ------------------------------------------------------------------ analysis

COMPARE = ('anchor', 'duplicate_4', 'independent_4', 'random_4', 'wide', 'random_encoder', 'anchor_all')
BANKS = ('residual_4', 'long_2', 'random_4', 'independent_4')


def _scores(out):
    res = {}
    for p in sorted((Path(out) / 'raw').glob('*.json')):
        d = json.loads(p.read_text())
        res[(d['table'], d['seed'], d['family'])] = d['scores']
    return res


def ci95(values):
    """95 % t half-width (nan for one value)."""
    return _ci(values)[1]


def _metric(table):
    return 'R²' if table == 'california-housing' else 'acc.'


def analyze(out=OUT):
    out = Path(out)
    sc = _scores(out)
    tables = [t for t in TABLES if any(k[0] == t for k in sc)]
    budgets = ('full', 'l64')
    summary = {'scores': {}, 'differences': {}, 'geometry': {}, 'nonlinear_minus_linear': {}}
    lines = ['# Round 4: nonlinear probes of HNC members (generated tables)', '',
             'Points (accuracy or R² × 100), mean over seeds ± 95 % t half-width of paired per-seed '
             'differences. Probe families: `linear` (tuned logistic / clipped tuned ridge, protocol v2), '
             '`kernel` (RBF kernel ridge on the total-variance-scaled concatenation), `kernel_anchor` '
             '(anchor RBF kernel plus a tuned weight on the members\' mean RBF kernel; weight 0 allowed), '
             '`mlp` (one hidden layer, tuned weight decay). All hyperparameters by nested CV on the '
             'labelled rows only.', '']

    def get(t, s, fam, name, b):
        fam_eff = fam
        if fam == 'kernel_anchor' and name not in MULTI:
            fam_eff = 'kernel'                       # single-block sets: same as the plain kernel
        v = sc.get((t, s, fam_eff), {}).get(name, {}).get(b)
        return None if v is None else 100 * v

    def seeds_for(t, fam):
        return sorted(s for (tt, s, f) in sc if tt == t and f == fam)

    # Table 1: absolute scores.
    names = ('raw', 'anchor', 'anchor_all', 'duplicate_4', 'residual_4', 'residual_2', 'long_2', 'random_4',
             'independent_4', 'wide', 'random_encoder')
    for b in budgets:
        lines += [f'## Scores, {"full labels" if b == "full" else "64 labels"}', '',
                  '| table | probe | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
        for t in tables:
            for fam in PROBES:
                ss = seeds_for(t, 'kernel' if fam == 'kernel_anchor' else fam)
                if not ss:
                    continue
                row = []
                for n in names:
                    vals = [get(t, s, fam, n, b) for s in ss]
                    vals = [v for v in vals if v is not None]
                    row.append(f'{np.mean(vals):.1f}' if vals else '—')
                    if vals:
                        summary['scores'].setdefault(t, {}).setdefault(fam, {}).setdefault(b, {})[n] = \
                            float(np.mean(vals))
                lines.append(f'| {t} ({_metric(t)}) | {fam} | ' + ' | '.join(row) + ' |')
        lines.append('')

    # Table 2: bank minus control, per probe family.
    pooled = {}
    for b in budgets:
        lines += [f'## Bank minus control, {"full labels" if b == "full" else "64 labels"}', '',
                  '| table | probe | bank | ' + ' | '.join(f'− {c}' for c in COMPARE) + ' |',
                  '|---|---|---|' + '---|' * len(COMPARE)]
        for t in tables:
            for fam in PROBES:
                ss = seeds_for(t, 'kernel' if fam == 'kernel_anchor' else fam)
                if not ss:
                    continue
                for bank in BANKS:
                    row = []
                    for c in COMPARE:
                        if c == bank:
                            row.append('—')
                            continue
                        d = [get(t, s, fam, bank, b) - get(t, s, fam, c, b) for s in ss
                             if get(t, s, fam, bank, b) is not None and get(t, s, fam, c, b) is not None]
                        if not d:
                            row.append('—')
                            continue
                        m, h = float(np.mean(d)), ci95(d)
                        summary['differences'].setdefault(t, {}).setdefault(fam, {}).setdefault(b, {}) \
                            .setdefault(bank, {})[c] = dict(mean=m, ci95=h, n=len(d))
                        pooled.setdefault((fam, b, bank, c), []).append(m)
                        row.append(f'{m:+.1f} ± {h:.1f}')
                    lines.append(f'| {t} | {fam} | {bank} | ' + ' | '.join(row) + ' |')
        lines.append('')

    # Table 3: pooled over tables.
    lines += ['## Pooled over tables (mean of table means ± 95 % interval across tables)', '',
              '| labels | probe | bank | ' + ' | '.join(f'− {c}' for c in COMPARE) + ' |',
              '|---|---|---|' + '---|' * len(COMPARE)]
    summary['pooled'] = {}
    for b in budgets:
        for fam in PROBES:
            for bank in BANKS:
                row = []
                for c in COMPARE:
                    v = pooled.get((fam, b, bank, c))
                    if not v or c == bank:
                        row.append('—')
                        continue
                    m, h = float(np.mean(v)), ci95(v)
                    summary['pooled'][f'{fam}|{b}|{bank}|{c}'] = dict(mean=m, ci95=h, n=len(v))
                    row.append(f'{m:+.1f} ± {h:.1f}')
                lines.append(f'| {b} | {fam} | {bank} | ' + ' | '.join(row) + ' |')
    lines.append('')

    # Table 4: nonlinear minus linear on the same feature set.
    lines += ['## Nonlinear probe minus linear probe on the same features', '',
              '| table | labels | probe | ' + ' | '.join(names) + ' |', '|---|---|---|' + '---|' * len(names)]
    for t in tables:
        for b in budgets:
            for fam in ('kernel', 'kernel_anchor', 'mlp'):
                ss = sorted(set(seeds_for(t, 'linear')) & set(seeds_for(t, 'kernel' if fam == 'kernel_anchor'
                                                                        else fam)))
                if not ss:
                    continue
                row = []
                for n in names:
                    if fam == 'kernel_anchor' and n not in MULTI:
                        row.append('—')
                        continue
                    d = [get(t, s, fam, n, b) - get(t, s, 'linear', n, b) for s in ss
                         if get(t, s, fam, n, b) is not None and get(t, s, 'linear', n, b) is not None]
                    if not d:
                        row.append('—')
                        continue
                    summary['nonlinear_minus_linear'].setdefault(t, {}).setdefault(b, {}).setdefault(fam, {})[n] = \
                        dict(mean=float(np.mean(d)), ci95=ci95(d))
                    row.append(f'{np.mean(d):+.1f} ± {ci95(d):.1f}')
                lines.append(f'| {t} | {b} | {fam} | ' + ' | '.join(row) + ' |')
    lines.append('')

    # Table 5: member geometry.
    lines += ['## Member geometry (last tap, probe-pool rows, mean over seeds and members)', '',
              '| table | bank | held-out drift / output var. | affine R² | kernel R² | CG rel. residual | '
              'wall time per member (s) |', '|---|---|---|---|---|---|---|']
    for t in tables:
        metas = [json.loads(p.read_text()) for p in sorted(FEATURES.glob(f'{t}_s*.json'))]
        if not metas:
            continue
        for bank in ('residual', 'long', 'random', 'independent'):
            ms = [m for meta in metas for m in meta['members'].get(bank, [])]
            if not ms:
                continue
            g = lambda k: (f'{np.mean([m[k] for m in ms]):.3f}' if k in ms[0] else '—')  # noqa: E731
            wall = ([m['wall_time'] for m in ms] if 'wall_time' in ms[0]
                    else [x for meta in metas for x in meta['times'].get('independent', [])])
            summary['geometry'].setdefault(t, {})[bank] = {k: float(np.mean([m[k] for m in ms]))
                                                           for k in ms[0] if isinstance(ms[0][k], (int, float))}
            lines.append(f'| {t} | {bank} | {g("heldout_drift_rel")} | {g("affine_r2")} | {g("kernel_r2")} | '
                         f'{g("mean_cg_relative_residual")} | {np.mean(wall):.0f} |')
    lines.append('')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tables.md').write_text('\n'.join(lines))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('\n'.join(lines))


def run_parallel(fn, units, workers):
    if workers <= 1:
        return [fn(u) for u in units]
    with Pool(workers, maxtasksperchild=1) as p:
        return p.map(fn, units, chunksize=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['features', 'probe', 'analyze'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--tables', nargs='*', default=list(TABLES))
    p.add_argument('--seeds', nargs='*', type=int, default=list(SEEDS))
    p.add_argument('--families', nargs='*', default=list(PROBES))
    a = p.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.command == 'features':
        units = [(t, s, str(FEATURES)) for s in a.seeds for t in a.tables]
        run_parallel(features_unit, units, a.workers)
    elif a.command == 'probe':
        # Slowest families first so the pool stays busy at the end.
        order = sorted(a.families, key=lambda f: {'mlp': 0, 'kernel_anchor': 1, 'kernel': 2}.get(f, 3))
        units = [(t, s, f, a.out) for f in order for t in a.tables for s in a.seeds
                 if (FEATURES / f'{t}_s{s}.npz').exists()]
        run_parallel(probe_unit, units, a.workers)
    else:
        analyze(a.out)


if __name__ == '__main__':
    main()
