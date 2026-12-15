"""Smoke benchmark: the default HNC tabular pilot over every manifest dataset.

For each dataset, objective and seed this rebuilds the pipeline of
``hnc_repr.tabular.main`` from its parts (``pretrain``, ``functional_model``,
``corrupt``, ``continuation_step``) on a mixed-type table loaded through its
frozen split manifest, then scores frozen probes on:

* raw: the encoded input columns,
* anchor: the pretrained encoder's embedding,
* hnc_ensemble: anchor plus the HNC continuation endpoints,
* independent_ensemble: anchor plus independently pretrained encoders.

Classification uses ``probes.probe`` (logistic regression, accuracy).
Regression uses ``ridge_probe`` below (ridge regression, test R^2), with the
same per-block normalisation. No labels enter pretraining or continuation.

    python -m hnc_repr.experiments.run_benchmark --seeds 0 1 2 3 4 --jobs 4
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from ..core import continuation_step
from ..datasets import available, encode, get_splits, load_manifest, load_table
from ..objectives import linear_cka, logdet_gain, residual_novelty
from ..probes import probe
from ..tabular import corrupt, functional_model, pretrain

DEFAULTS = dict(members=2, steps=10, pretrain_steps=300, width=64, embedding=16,
                steering_size=256, cg_steps=12, damping=1e-3, step_size=.1, tolerance=1e-4,
                corruption=.3, probe_c=1., ridge_alpha=1., min_count=1)


def ridge_probe(train_blocks, test_blocks, y_train, y_test, *, alpha=1., dimension=None, seed=0):
    """Ridge counterpart of ``probes.probe`` for regression; returns test R^2.

    Blocks are standardised on training rows and scaled by 1/sqrt(width), as in
    ``probes.probe``; the target is standardised on training rows.
    """
    xs, ts = [], []
    for a, b in zip(train_blocks, test_blocks, strict=True):
        scaler = StandardScaler().fit(a)
        xs.append(scaler.transform(a) / np.sqrt(a.shape[1]))
        ts.append(scaler.transform(b) / np.sqrt(a.shape[1]))
    x, t = np.concatenate(xs, axis=1), np.concatenate(ts, axis=1)
    if dimension is not None and dimension < x.shape[1]:
        pca = PCA(n_components=min(dimension, x.shape[0] - 1), random_state=seed).fit(x)
        x, t = pca.transform(x), pca.transform(t)
    mu, sd = y_train.mean(), y_train.std() or 1.
    model = Ridge(alpha=alpha).fit(x, (y_train - mu) / sd)
    return float(r2_score(y_test, model.predict(t) * sd + mu))


def run_one(dataset, seed, objective, cfg=None):
    """One pilot run on one dataset; returns a JSON-serialisable report."""
    cfg = {**DEFAULTS, **(cfg or {})}
    torch.set_num_threads(1)
    start = time.perf_counter()
    manifest = load_manifest(dataset)
    table = load_table(dataset, manifest=manifest)
    parts = get_splits(dataset, seed, manifest=manifest)
    enc = encode(table, parts[0], min_count=cfg['min_count'])
    x, y = enc.x, table.y
    pool, steer, hold, tr, te = [x[idx] for idx in parts]
    ytr, yte = y[parts[3]], y[parts[4]]
    classification = table.task == 'classification'
    if classification and (len(np.unique(ytr)) < 2 or not set(yte).issubset(set(ytr))):
        raise ValueError(f'{dataset} seed {seed}: probe training partition lacks classes')
    gen = torch.Generator().manual_seed(seed + 42)
    steer = steer[:cfg['steering_size']]
    sc, _ = corrupt(steer, pool, cfg['corruption'], gen)
    hc, hm = corrupt(hold, pool, cfg['corruption'], gen)
    sx, hx = torch.cat([steer, sc]), torch.cat([hold, hc])

    t_build = time.perf_counter()
    anchor = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'], seed, cfg['corruption'])
    anchor_time = time.perf_counter() - t_build
    t0, run = functional_model(anchor)
    teacher = run(t0, sx)[0].detach()
    hold_teacher = run(t0, hx)[0].detach()
    members, logs = [t0], []
    t_hnc = time.perf_counter()
    for i in range(cfg['members']):
        blocks = [run(t, steer)[1].detach() for t in members]
        existing = torch.cat(blocks, dim=1)

        def score(t, blocks=blocks, existing=existing):
            z = run(t, steer)[1]
            if objective == 'cka':
                return -torch.stack([linear_cka(z, b) for b in blocks]).mean()
            if objective == 'logdet':
                return logdet_gain(z, existing)
            return residual_novelty(z, existing)
        t = t0.clone()
        for s in range(cfg['steps']):
            t, info = continuation_step(
                t, lambda v: run(v, sx)[0], teacher,
                None if s == 0 or objective == 'random' else score,
                damping=cfg['damping'], step_size=cfg['step_size'], cg_steps=cfg['cg_steps'],
                tolerance=cfg['tolerance'], generator=gen)
            logs.append(dict(member=i + 1, step=s, **info))
        members.append(t)
    hnc_time = time.perf_counter() - t_hnc

    if classification:
        def evaluate(a, b, dimension=None):
            return probe(a, b, ytr, yte, c=cfg['probe_c'], dimension=dimension, seed=seed)
    else:
        def evaluate(a, b, dimension=None):
            return ridge_probe(a, b, ytr, yte, alpha=cfg['ridge_alpha'], dimension=dimension, seed=seed)

    with torch.no_grad():
        zs = [run(t, tr)[1].numpy() for t in members]
        zt = [run(t, te)[1].numpy() for t in members]
        member_metrics = []
        for t in members:
            pred = run(t, hx)[0]
            r, m = pred[len(hold):].chunk(2, dim=1)
            member_metrics.append({
                'heldout_teacher_mse': float((pred - hold_teacher).square().mean()),
                'heldout_reconstruction_mse': float((r - hold).square().mean()),
                'heldout_mask_accuracy': float(((m > 0) == hm).float().mean()),
                'relative_weight_distance': float((t - t0).norm() / t0.norm()),
                'heldout_residual_novelty': None})
        # Out-of-sample novelty of each endpoint against the anchor, on held-out clean rows.
        zh = [run(t, hold)[1] for t in members]
        for k in range(1, len(members)):
            member_metrics[k]['heldout_residual_novelty'] = float(residual_novelty(zh[k], zh[0]))
        t_ind = time.perf_counter()
        izs, izt = [zs[0]], [zt[0]]
        for i in range(cfg['members']):
            model = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'],
                             seed + i + 100, cfg['corruption'])
            izs.append(model(tr)[1].numpy())
            izt.append(model(te)[1].numpy())
        independent_time = time.perf_counter() - t_ind
        scores = {
            'raw': evaluate([tr.numpy()], [te.numpy()]),
            'anchor': evaluate(zs[:1], zt[:1]),
            'hnc_ensemble': evaluate(zs, zt),
            'independent_ensemble': evaluate(izs, izt),
            'hnc_dimension_matched': evaluate(zs, zt, cfg['embedding']),
            'independent_dimension_matched': evaluate(izs, izt, cfg['embedding']),
        }
    drift = [mm['heldout_teacher_mse'] for mm in member_metrics[1:]]
    return {
        'dataset': dataset, 'seed': seed, 'objective': objective, 'task': table.task,
        'metric': 'accuracy' if classification else 'r2',
        'manifest_sha256': manifest['sha256'],
        'split_sha256': manifest['splits'][str(seed)]['sha256'],
        'config': cfg, 'input_columns': int(x.shape[1]), 'numeric_features': enc.n_numeric_features,
        'categorical_cardinalities': enc.cardinalities,
        'split_sizes': dict(zip(['pretrain', 'steer', 'source_holdout', 'probe_train', 'probe_test'],
                                map(len, parts))),
        'scores': scores,
        'max_heldout_teacher_mse': max(drift), 'mean_heldout_teacher_mse': float(np.mean(drift)),
        'accepted_steps': int(sum(l['accepted'] for l in logs)), 'total_steps': len(logs),
        'member_metrics': member_metrics, 'steps': logs,
        'time_s': {'anchor_pretrain': anchor_time, 'hnc_continuation': hnc_time,
                   'independent_pretrain': independent_time,
                   'total': time.perf_counter() - start},
    }


def _task(args):
    dataset, seed, objective, cfg, out = args
    path = Path(out) / 'runs' / f'{dataset}_{objective}_s{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    report = run_one(dataset, seed, objective, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    print(f"{dataset} {objective} seed {seed}: {report['scores']} "
          f"drift {report['max_heldout_teacher_mse']:.2e} ({report['time_s']['total']:.1f}s)", flush=True)
    return report


def _interval(d):
    """Mean and 95% t-interval half-width of paired differences across seeds."""
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()), float('nan')
    half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(half)


def _fmt(mean, half, digits=3):
    return f'{mean:+.{digits}f} ± {half:.{digits}f}'


def summarise(out):
    """Aggregate run JSONs into ``summary.json`` and return markdown tables."""
    runs = [json.loads(p.read_text()) for p in sorted((Path(out) / 'runs').glob('*.json'))]
    groups = {}
    for r in runs:
        groups.setdefault((r['dataset'], r['objective']), []).append(r)
    rows, md = [], []
    head = ('| dataset | task (metric) | cols in | objective | seeds | raw | anchor | HNC ens. | indep. ens. '
            '| HNC − anchor | HNC − indep. | held-out drift (max MSE) | accepted steps | HNC s | indep. s |')
    md += [head, '|' + '---|' * (head.count('|') - 1)]
    for (d, o), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r['seed'])
        sc = {k: np.array([r['scores'][k] for r in rs]) for k in rs[0]['scores']}
        da = _interval(sc['hnc_ensemble'] - sc['anchor'])
        di = _interval(sc['hnc_ensemble'] - sc['independent_ensemble'])
        dm = _interval(sc['hnc_dimension_matched'] - sc['anchor'])
        drift = np.array([r['max_heldout_teacher_mse'] for r in rs])
        acc = sum(r['accepted_steps'] for r in rs), sum(r['total_steps'] for r in rs)
        th = np.mean([r['time_s']['hnc_continuation'] for r in rs])
        ti = np.mean([r['time_s']['independent_pretrain'] for r in rs])
        row = dict(dataset=d, objective=o, task=rs[0]['task'], metric=rs[0]['metric'],
                   input_columns=rs[0]['input_columns'], seeds=[r['seed'] for r in rs],
                   means={k: float(v.mean()) for k, v in sc.items()},
                   hnc_minus_anchor=da, hnc_minus_independent=di,
                   hnc_dimension_matched_minus_anchor=dm,
                   max_heldout_teacher_mse_mean=float(drift.mean()),
                   max_heldout_teacher_mse_max=float(drift.max()),
                   accepted_steps=acc, hnc_seconds=float(th), independent_seconds=float(ti))
        rows.append(row)
        md.append(f"| {d} | {row['task']} ({row['metric']}) | {row['input_columns']} | {o} | {len(rs)} "
                  f"| {sc['raw'].mean():.3f} | {sc['anchor'].mean():.3f} | {sc['hnc_ensemble'].mean():.3f} "
                  f"| {sc['independent_ensemble'].mean():.3f} | {_fmt(*da)} | {_fmt(*di)} "
                  f"| {drift.mean():.1e} (max {drift.max():.1e}) | {acc[0]}/{acc[1]} | {th:.1f} | {ti:.1f} |")
    (Path(out) / 'summary.json').write_text(json.dumps(rows, indent=1))
    return rows, '\n'.join(md)


def check_reproducible(dataset, seed, objective, out):
    """Re-run one configuration and compare it with the stored run."""
    stored = json.loads((Path(out) / 'runs' / f'{dataset}_{objective}_s{seed}.json').read_text())
    fresh = run_one(dataset, seed, objective, stored['config'])
    keys = ('scores', 'member_metrics', 'steps', 'split_sha256', 'manifest_sha256')
    return all(stored[k] == json.loads(json.dumps(fresh[k])) for k in keys)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', nargs='*', default=None)
    p.add_argument('--objectives', nargs='*', default=['residual', 'cka'])
    p.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--out', default='results/e3_benchmark')
    p.add_argument('--summarise', action='store_true', help='Only aggregate existing runs')
    args = p.parse_args()
    if args.summarise:
        print(summarise(args.out)[1])
        return
    tasks = [(d, s, o, None, args.out) for d in (args.datasets or available())
             for o in args.objectives for s in args.seeds]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            list(ex.map(_task, tasks))
    else:
        for t in tasks:
            _task(t)


if __name__ == '__main__':
    main()
