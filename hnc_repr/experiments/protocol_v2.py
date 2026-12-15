"""F2: evaluation protocol v2. Which probe is immune to the duplicated-block artefact?

Usage:
    python -m hnc_repr.experiments.protocol_v2 run --out results/f2_protocol --workers 4
    python -m hnc_repr.experiments.protocol_v2 analyze --out results/f2_protocol

Setting: E2's members=4 cells (step 0.2, tolerance 1e-2, 10 continuation steps,
12 CG steps, damping 1e-3) on ``synthetic`` and ``breast-cancer``, seeds 0 to 4,
with the anchor, splits, corruption draws and teacher rebuilt exactly as in E2
(``h2_pareto.Context``). Methods: residual, logdet, cka and random steering,
plus the standard control set (``hnc_repr.controls``): anchor, raw, raw +
anchor, duplicated anchor, independent ensemble and wider anchor, at 2 and 4
members.

Every representation is probed with six variants on E2's probe pool (probe-train
plus probe-test, 10 stratified 50/50 resplits per seed; "full" uses the whole
train half, "l64" a class-covering 64-row subset of it):

  a: block scaling, C = 1 (round 1 ``probes.probe``)
  b: block scaling, nested-tuned C on E1's grid 1e-3..1e3 (E1 ``tuned_probe``)
  c: global standardisation, C = 1
  d: global standardisation, nested-tuned C (grid 1e-2..1e5, ``probes.V2_CS``)
  e: total-variance scaling (duplication-invariant), C = 1
  f: total-variance scaling, nested-tuned C

The E5 protocol (single original probe split, 64-label draws) is also rerun for
the anchor and duplicated anchor.
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from ..controls import control_set, encoder, pretrain_independent, pretrain_wide
from ..core import continuation_step
from ..evaluation import DEFAULT_CS as E1_CS, sample_label_budget
from ..novelty import novelty_report
from ..objectives import linear_cka, logdet_gain, residual_novelty
from ..probes import probe
from .h2_pareto import DEFAULTS as H2_DEFAULTS, Context, ci95

VARIANTS = {
    'a': dict(scaling='block', c=1.0),
    'b': dict(scaling='block', c='tuned', cs=E1_CS),
    'c': dict(scaling='global', c=1.0),
    'd': dict(scaling='global', c='tuned'),
    'e': dict(scaling='total', c=1.0),
    'f': dict(scaling='total', c='tuned'),
}
VARIANT_LABELS = {
    'a': 'block, C=1 (round 1)', 'b': 'block, tuned C (E1)', 'c': 'global, C=1',
    'd': 'global, tuned C', 'e': 'total, C=1', 'f': 'total, tuned C',
}
OBJECTIVES = ('residual', 'logdet', 'cka', 'random')
DEFAULTS = dict(H2_DEFAULTS, members=4, steps=10, cg_steps=12, step_size=0.2, tolerance=1e-2,
                repeats=10, label_budget=64, e5_draws=5)


def build_bank(ctx, method):
    """E2's ``build_hnc`` loop with ``diagnostics=True``; returns member thetas and logs."""
    cfg, run = ctx.cfg, ctx.run
    gen = ctx.generator()
    members, logs = [ctx.t0], []
    output = lambda v: run(v, ctx.sx)[0]  # noqa: E731
    embed = lambda t: (lambda x: run(t, x)[1])  # noqa: E731
    for i in range(cfg['members']):
        start = time.perf_counter()
        with torch.no_grad():
            blocks = [run(t, ctx.steer)[1] for t in members]
        existing = torch.cat(blocks, dim=1)

        def objective(t):
            z = run(t, ctx.steer)[1]
            if method == 'cka':
                return -torch.stack([linear_cka(z, b) for b in blocks]).mean()
            if method == 'logdet':
                return logdet_gain(z, existing)
            return residual_novelty(z, existing)
        t, accepted, cg = ctx.t0.clone(), 0, []
        for s in range(cfg['steps']):
            use = None if s == 0 or method == 'random' else objective
            t, info = continuation_step(t, output, ctx.teacher, use, damping=cfg['damping'],
                                        step_size=cfg['step_size'], cg_steps=cfg['cg_steps'],
                                        tolerance=cfg['tolerance'], generator=gen, diagnostics=True)
            accepted += info['accepted']
            cg.append(info.get('cg_relative_residual', float('nan')))
        wall = time.perf_counter() - start
        with torch.no_grad():
            drift = float((run(t, ctx.hx)[0] - ctx.hold_teacher).square().mean())
        nov = novelty_report(embed(t), [embed(p) for p in members], ctx.steer, ctx.oos)
        logs.append(dict(member=i + 1, wall_time=wall, accepted_steps=accepted,
                         heldout_teacher_mse=drift, cg_relative_residual_mean=float(np.nanmean(cg)),
                         cg_relative_residual_max=float(np.nanmax(cg)), **nov))
        members.append(t)
    return members[1:], logs


def pool_scores(ctx, blocks, variant):
    """Mean accuracy over E2's resplits for 'full' and 'l<budget>' label sets."""
    out = {}
    for name, which in (('full', 0), (f"l{ctx.cfg['label_budget']}", 2)):
        accs = [probe([b[split[which]] for b in blocks], [b[split[1]] for b in blocks],
                      ctx.probe_y[split[which]], ctx.probe_y[split[1]], seed=ctx.seed, **variant)
                for split in ctx.splits]
        out[name] = float(np.mean(accs))
    return out


def e5_scores(ctx, blocks, variant, n_train):
    """E5 protocol: the original probe-train / probe-test split, full and 64-label draws."""
    y = ctx.probe_y
    tr, te = np.arange(n_train), np.arange(n_train, len(y))
    full = probe([b[tr] for b in blocks], [b[te] for b in blocks], y[tr], y[te], seed=ctx.seed, **variant)
    rng = np.random.default_rng(ctx.seed + 31)
    low = []
    for _ in range(ctx.cfg['e5_draws']):
        idx = tr[sample_label_budget(y[tr], ctx.cfg['label_budget'], rng)]
        low.append(probe([b[idx] for b in blocks], [b[te] for b in blocks], y[idx], y[te],
                         seed=ctx.seed, **variant))
    return {'full': full, f"l{ctx.cfg['label_budget']}": float(np.mean(low))}


def run_unit(args):
    dataset, seed, cfg, out = args
    path = Path(out) / 'raw' / f'{dataset}_s{seed}.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    t_start = time.perf_counter()
    ctx = Context(dataset, seed, cfg)
    pretrain_kw = dict(width=cfg['width'], embedding=cfg['embedding'], steps=cfg['pretrain_steps'],
                       corruption=cfg['corruption'], seed=seed)
    ind_models, ind_times = pretrain_independent(ctx.pool, cfg['members'], **pretrain_kw)
    wide, wide_times = {}, {}
    for m in (2, cfg['members']):
        model, wide_times[m] = pretrain_wide(ctx.pool, m, **pretrain_kw)
        wide[m] = encoder(model)(ctx.probe_x)
    reps = control_set(ctx.anchor_feats, raw=ctx.probe_x.numpy(),
                       independent=[encoder(m)(ctx.probe_x) for m in ind_models], wide=wide,
                       member_counts=(2, cfg['members']))
    member_logs = {}
    for method in OBJECTIVES:
        thetas, logs = build_bank(ctx, method)
        member_logs[method] = logs
        feats = [ctx.features(ctx.run, t) for t in thetas]
        for m in (2, cfg['members']):
            reps[f'{method}/m{m}'] = [ctx.anchor_feats] + feats[:m]
    scores = {name: {v: pool_scores(ctx, blocks, kw) for v, kw in VARIANTS.items()}
              for name, blocks in reps.items()}
    n_train = len(ctx.parts[3])
    e5 = {name: {v: e5_scores(ctx, reps[name], kw, n_train) for v, kw in VARIANTS.items()}
          for name in ('anchor', 'duplicate/m2', f"duplicate/m{cfg['members']}")}
    result = dict(dataset=dataset, seed=seed, cfg=cfg, probe_pool=len(ctx.probe_y),
                  steering_rows=len(ctx.steer), oos_rows=len(ctx.oos), e5_split=[n_train, len(ctx.probe_y) - n_train],
                  dims={k: int(sum(b.shape[1] for b in v)) for k, v in reps.items()},
                  timing=dict(anchor=ctx.pretrain_time, independent=ind_times, wide=wide_times,
                              unit=time.perf_counter() - t_start),
                  members=member_logs, scores=scores, e5=e5)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


# ---------------------------------------------------------------- analysis

def load_units(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / 'raw').glob('*.json'))]


def paired(units, dataset, key, a, b, variant, budget):
    """Paired per-seed difference a - b (b may be None for the raw score)."""
    vals = []
    for u in units:
        if u['dataset'] != dataset:
            continue
        s = u[key]
        va = s[a][variant][budget]
        vals.append(va - (s[b][variant][budget] if b else 0.0))
    return ci95(vals)


def analyze(out):
    units = load_units(out)
    datasets = sorted({u['dataset'] for u in units})
    budgets = sorted(units[0]['scores']['anchor']['a'])
    ks = sorted({int(n.split('/m')[1]) for n in units[0]['scores'] if '/m' in n})
    reps = list(units[0]['scores'])
    summary = dict(seeds=sorted({u['seed'] for u in units}), variants=VARIANT_LABELS, cells=[])
    for dataset in datasets:
        for budget in budgets:
            for v in VARIANTS:
                cell = dict(dataset=dataset, labels=budget, variant=v,
                            accuracy={r: paired(units, dataset, 'scores', r, None, v, budget) for r in reps},
                            vs_anchor={r: paired(units, dataset, 'scores', r, 'anchor', v, budget)
                                       for r in reps if r != 'anchor'},
                            e5_duplicate_gain={f'm{k}': paired(units, dataset, 'e5', f'duplicate/m{k}', 'anchor',
                                                               v, budget) for k in ks})
                for k in ks:
                    for ref in ('duplicate', 'independent', 'wide'):
                        cell[f'vs_{ref}_m{k}'] = {f'{o}/m{k}': paired(units, dataset, 'scores', f'{o}/m{k}',
                                                                     f'{ref}/m{k}', v, budget)
                                                  for o in OBJECTIVES + ('independent', 'wide')
                                                  if o != ref}
                summary['cells'].append(cell)
    # Rank agreement: Spearman correlation of mean gains over the anchor across representations.
    agree = []
    for dataset in datasets:
        for budget in budgets:
            cells = {c['variant']: c for c in summary['cells']
                     if c['dataset'] == dataset and c['labels'] == budget}
            names = sorted(cells['a']['vs_anchor'])
            for ref in ('d', 'f'):
                base = [cells[ref]['vs_anchor'][n][0] for n in names]
                for v in VARIANTS:
                    rho = spearmanr(base, [cells[v]['vs_anchor'][n][0] for n in names]).statistic
                    agree.append(dict(dataset=dataset, labels=budget, reference=ref, variant=v, spearman=float(rho)))
    summary['rank_agreement'] = agree
    novelty = {}
    for dataset in datasets:
        for o in OBJECTIVES:
            ins = [np.mean([m['novelty_in_sample'] for m in u['members'][o]]) for u in units if u['dataset'] == dataset]
            outs = [np.mean([m['novelty_out_of_sample'] for m in u['members'][o]]) for u in units if u['dataset'] == dataset]
            ratio = [np.mean([m['novelty_in_over_out'] for m in u['members'][o]]) for u in units if u['dataset'] == dataset]
            drift = [np.mean([m['heldout_teacher_mse'] for m in u['members'][o]]) for u in units if u['dataset'] == dataset]
            cg = [np.mean([m['cg_relative_residual_mean'] for m in u['members'][o]]) for u in units if u['dataset'] == dataset]
            novelty[f'{dataset}/{o}'] = dict(in_sample=ci95(ins), out_of_sample=ci95(outs), ratio=ci95(ratio),
                                             heldout_teacher_mse=ci95(drift), cg_relative_residual=ci95(cg))
    summary['members'] = novelty
    summary['unit_time_s'] = ci95([u['timing']['unit'] for u in units])
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    (Path(out) / 'tables.md').write_text(tables(summary, ks))
    return summary


def fmt(ci, scale=100):
    m, h = ci
    return f'{m*scale:+.1f} ± {h*scale:.1f}' if np.isfinite(h) else f'{m*scale:+.1f}'


def tables(summary, ks):
    lines = ['# F2 tables', '',
             'Accuracy differences in points (mean over 5 seeds ± 95% t half-width, paired by seed).',
             'Variants: ' + '; '.join(f'**{k}** = {v}' for k, v in VARIANT_LABELS.items()), '']
    cells = summary['cells']
    datasets = sorted({c['dataset'] for c in cells})
    budgets = sorted({c['labels'] for c in cells})
    lines += ['## Duplicated-anchor gain over the anchor (E2 probe pool)', '',
              '| dataset | labels | members | ' + ' | '.join(VARIANTS) + ' |',
              '|---|---|---|' + '---|' * len(VARIANTS)]
    for d in datasets:
        for b in budgets:
            for k in ks:
                row = [fmt(c['vs_anchor'][f'duplicate/m{k}']) for c in cells
                       if c['dataset'] == d and c['labels'] == b]
                lines.append(f'| {d} | {b} | {k} | ' + ' | '.join(row) + ' |')
    lines += ['', '## Duplicated-anchor gain, E5 protocol (single original split)', '',
              '| dataset | labels | members | ' + ' | '.join(VARIANTS) + ' |',
              '|---|---|---|' + '---|' * len(VARIANTS)]
    for d in datasets:
        for b in budgets:
            for k in ks:
                row = [fmt(c['e5_duplicate_gain'][f'm{k}']) for c in cells if c['dataset'] == d and c['labels'] == b]
                lines.append(f'| {d} | {b} | {k} | ' + ' | '.join(row) + ' |')
    for d in datasets:
        for b in budgets:
            lines += ['', f'## {d}, labels {b}', '', '### Accuracy (%)', '',
                      '| representation | ' + ' | '.join(VARIANTS) + ' |', '|---|' + '---|' * len(VARIANTS)]
            cs = [c for c in cells if c['dataset'] == d and c['labels'] == b]
            for r in cs[0]['accuracy']:
                lines.append(f'| {r} | ' + ' | '.join(f"{c['accuracy'][r][0]*100:.1f}" for c in cs) + ' |')
            for ref in ('anchor', 'duplicate', 'independent', 'wide'):
                for k in (ks if ref != 'anchor' else [None]):
                    key = 'vs_anchor' if ref == 'anchor' else f'vs_{ref}_m{k}'
                    title = 'Gain over anchor' if ref == 'anchor' else f'Difference vs {ref}/m{k}'
                    lines += ['', f'### {title}', '', '| representation | ' + ' | '.join(VARIANTS) + ' |',
                              '|---|' + '---|' * len(VARIANTS)]
                    for r in cs[0][key]:
                        lines.append(f'| {r} | ' + ' | '.join(fmt(c[key][r]) for c in cs) + ' |')
    lines += ['', '## Rank agreement (Spearman, mean gain over anchor across representations)', '',
              '| dataset | labels | reference | ' + ' | '.join(VARIANTS) + ' |', '|---|---|---|' + '---|' * len(VARIANTS)]
    ra = summary['rank_agreement']
    for d in datasets:
        for b in budgets:
            for ref in ('d', 'f'):
                row = [f"{a['spearman']:.2f}" for a in ra if a['dataset'] == d and a['labels'] == b and a['reference'] == ref]
                lines.append(f'| {d} | {b} | {ref} | ' + ' | '.join(row) + ' |')
    lines += ['', '## Members: drift, novelty and CG residual (mean over members and seeds)', '',
              '| dataset/objective | held-out teacher MSE | novelty in-sample | novelty out-of-sample | in/out ratio | CG relative residual |',
              '|---|---|---|---|---|---|']
    for k, v in summary['members'].items():
        lines.append(f"| {k} | {v['heldout_teacher_mse'][0]:.2e} | {v['in_sample'][0]:.3f} ± {v['in_sample'][1]:.3f} | "
                     f"{v['out_of_sample'][0]:.3f} ± {v['out_of_sample'][1]:.3f} | {v['ratio'][0]:.2f} ± {v['ratio'][1]:.2f} | "
                     f"{v['cg_relative_residual'][0]:.2f} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=['run', 'analyze'])
    p.add_argument('--out', default='results/f2_protocol')
    p.add_argument('--datasets', nargs='+', default=['synthetic', 'breast-cancer'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--repeats', type=int, default=DEFAULTS['repeats'])
    args = p.parse_args(argv)
    if args.command == 'run':
        cfg = dict(DEFAULTS, repeats=args.repeats)
        jobs = [(d, s, cfg, args.out) for d in args.datasets for s in args.seeds]
        with Pool(args.workers) as pool:
            for path in pool.imap_unordered(run_unit, jobs):
                print(path, flush=True)
    analyze(args.out)


if __name__ == '__main__':
    main()
