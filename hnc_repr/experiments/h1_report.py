"""Aggregate E1 raw JSON into paired-difference tables (mean and 95% t-interval across seeds).

Usage: python -m hnc_repr.experiments.h1_report results/e1_h1_sweep
Writes `summary.md` and `summary.json` next to the `raw/` folder.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def paired(a, b):
    """Mean of a - b across seeds with a two-sided 95% t-interval."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return mean, float('nan'), float('nan'), n
    half = float(stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half, n


def fmt(cell, scale=100):
    mean, lo, hi, _ = cell
    mark = '**' if lo > 0 or hi < 0 else ''
    return f'{mark}{scale*mean:+.1f} [{scale*lo:+.1f}, {scale*hi:+.1f}]{mark}'


def load(root):
    runs = [json.loads(p.read_text()) for p in sorted(Path(root, 'raw').glob('*.json'))]
    by = {}
    for r in runs:
        by.setdefault(r['dataset'], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r['seed'])
    return by


def values(rs, budget, name, metric):
    return [r['results'][budget]['metrics'][name][metric] for r in rs]


def comparisons(obj, m):
    h = f'hnc:{obj}/m{m}'
    return {
        'HNC bank - anchor': (h, 'anchor'),
        'HNC bank - independent': (h, f'independent/m{m}'),
        'HNC bank - duplicated anchor': (h, f'anchor_dup/m{m}'),
        'duplicated anchor - anchor': (f'anchor_dup/m{m}', 'anchor'),
        'HNC bank - wide anchor': (h, f'wide/m{m}'),
        'HNC PCA16 - anchor': (f'hnc_pca:{obj}/m{m}', 'anchor'),
        'HNC PCA16 - independent PCA16': (f'hnc_pca:{obj}/m{m}', f'independent_pca/m{m}'),
        'raw+HNC - raw+anchor': (f'raw+hnc:{obj}/m{m}', 'raw+anchor'),
    }


def main(root):
    by = load(root)
    lines, summary = ['# E1 summary tables (generated)', ''], {}
    lines.append('Cells: mean paired difference in percentage points across seeds, with 95% t-interval. '
                 'Bold when the interval excludes zero.\n')
    for ds, rs in by.items():
        r0 = rs[0]
        budgets = [b for b in r0['results']
                   if b == 'full' or int(b) < r0['split_sizes']['probe_train']]
        seeds = [r['seed'] for r in rs]
        summary[ds] = {'seeds': seeds, 'budgets': budgets, 'cells': {}}
        lines.append(f'## {ds} (seeds {seeds}; label pool {r0["split_sizes"]["probe_train"]}, '
                     f'test {r0["split_sizes"]["probe_test"]})\n')
        # Absolute means.
        for metric in ('accuracy', 'auroc'):
            lines.append(f'### Mean {metric} (%) by label budget\n')
            lines.append('| representation | ' + ' | '.join(budgets) + ' |')
            lines.append('|---|' + '---|' * len(budgets))
            names = ['raw', 'anchor', 'raw+anchor']
            for m in r0['member_grid']:
                names += [f'anchor_dup/m{m}', f'independent/m{m}', f'wide/m{m}'] + [f'hnc:{o}/m{m}' for o in r0['objectives']]
            for name in names:
                row = [f'{100*np.mean(values(rs, b, name, metric)):.1f}' for b in budgets]
                lines.append(f'| {name} | ' + ' | '.join(row) + ' |')
            lines.append('')
        for metric in ('accuracy', 'auroc', 'log_loss'):
            for label in comparisons('x', 1):
                lines.append(f'### {label}: {metric}\n')
                lines.append('| objective | members | ' + ' | '.join(budgets) + ' |')
                lines.append('|---|---|' + '---|' * len(budgets))
                for obj in r0['objectives']:
                    for m in r0['member_grid']:
                        a, b = comparisons(obj, m)[label]
                        cells = [paired(values(rs, bud, a, metric), values(rs, bud, b, metric))
                                 for bud in budgets]
                        summary[ds]['cells'][f'{metric}|{label}|{obj}|{m}'] = cells
                        scale = 1 if metric == 'log_loss' else 100
                        txt = [fmt(c, scale) if scale == 100 else
                               f'{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]' for c in cells]
                        lines.append(f'| {obj} | {m} | ' + ' | '.join(txt) + ' |')
                lines.append('')
        # Construction cost and drift.
        lines.append('### Construction wall time per member (s, single thread) and source drift\n')
        ind = np.mean([np.mean(r['timing']['independent_pretrain_s']) for r in rs])
        anc = np.mean([r['timing']['anchor_pretrain_s'] for r in rs])
        lines.append(f'Independent pretraining: {ind:.2f} s per member (anchor, first fit incl. warm-up: {anc:.2f} s). '
                     'Wide anchors: ' + ', '.join(
                         f'm{m} {np.mean([r["timing"]["wide_pretrain_s"][str(m)] for r in rs]):.2f} s'
                         for m in r0['member_grid']) + '.\n')
        lines.append('| objective | HNC s/member | ratio to independent | accepted-step rate | '
                     'held-out teacher MSE (mean over members) | held-out recon MSE (anchor) | held-out recon MSE (members) |')
        lines.append('|---|---|---|---|---|---|---|')
        for obj in r0['objectives']:
            h = np.mean([np.mean(r['timing']['hnc_member_s'][obj]) for r in rs])
            acc = np.mean([r['steps'][obj]['accepted_rate'] for r in rs])
            drift = np.mean([np.mean([m['heldout_teacher_mse'] for m in r['member_metrics'][obj]]) for r in rs])
            rec = np.mean([np.mean([m['heldout_reconstruction_mse'] for m in r['member_metrics'][obj]]) for r in rs])
            arec = np.mean([r['anchor_metrics']['heldout_reconstruction_mse'] for r in rs])
            lines.append(f'| {obj} | {h:.2f} | {h/ind:.2f} | {acc:.2f} | {drift:.2e} | {arec:.4f} | {rec:.4f} |')
        lines.append('')
    Path(root, 'summary.md').write_text('\n'.join(lines))
    Path(root, 'summary.json').write_text(json.dumps(summary, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/e1_h1_sweep')
