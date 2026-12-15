"""Summarise E4 solver_bench JSON into markdown tables with paired 95% intervals.

    python -m hnc_repr.experiments.solver_report results/e4_solver/raw_w64 --baseline 'fixed=0.001'
"""
import argparse
import glob
import json
from collections import defaultdict
import numpy as np
from scipy import stats

METRICS = [('accepted_rate', 'accept rate', '{:.2f}'), ('accepted_per_second', 'accepted/s', '{:.2f}'),
           ('solver_time', 'solver s', '{:.2f}'), ('heldout_teacher_mse', 'held-out drift', '{:.2e}'),
           ('heldout_novelty', 'held-out novelty', '{:.2e}'), ('cg_relative_residual', 'CG rel. resid (median)', '{:.2g}'),
           ('ensemble_accuracy', 'probe acc', '{:.3f}')]
PAIRED = ['accepted_per_second', 'heldout_teacher_mse', 'heldout_novelty', 'solver_time', 'ensemble_accuracy']
PROFILE = ['time_gradient', 'time_power', 'time_preconditioner', 'time_jvp', 'time_vjp', 'time_cg', 'time_restore']


def interval(x):
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def fmt(m, h, f='{:.3g}'):
    return f'{f.format(m)} ± {f.format(h)}'


def load(directory):
    recs = [json.load(open(f)) for f in sorted(glob.glob(directory + '/*.json'))]
    table = defaultdict(dict)   # (dataset, objective, setting) -> seed -> summary
    extra = {}
    for r in recs:
        extra[(r['dataset'], r['seed'])] = r
        for key, v in r['runs'].items():
            objective, setting = key.split('|')
            table[(r['dataset'], objective, setting)][r['seed']] = v['summary']
    return table, extra


def report(directory, baseline):
    table, extra = load(directory)
    lines = []
    groups = sorted({(d, o) for d, o, _ in table})
    for d, o in groups:
        sets = [s for (dd, oo, s) in table if (dd, oo) == (d, o)]
        sets.sort(key=lambda s: ('jacobi' in s, s.split('=')[0], float(s.split('=')[1].split('+')[0])))
        base = table[(d, o, baseline)]
        lines += [f'\n#### {d}, objective {o} (means over {len(base)} seeds)\n',
                  '| setting | damping used | ' + ' | '.join(m[1] for m in METRICS) + ' |',
                  '|---' * (len(METRICS) + 2) + '|']
        for s in sets:
            runs = table[(d, o, s)]
            vals = [np.mean([runs[k][m] for k in runs]) if m != 'cg_relative_residual'
                    else np.median([runs[k][m] for k in runs]) for m, _, _ in METRICS]
            damp = np.mean([runs[k]['damping'] for k in runs])
            lines.append(f'| {s} | {damp:.2g} | ' + ' | '.join(f.format(v) for v, (_, _, f) in zip(vals, METRICS)) + ' |')
        lines += [f'\nPaired difference against `{baseline}` (setting minus baseline, mean ± 95% t half-width across seeds):\n',
                  '| setting | ' + ' | '.join(PAIRED) + ' |', '|---' * (len(PAIRED) + 1) + '|']
        for s in sets:
            if s == baseline:
                continue
            runs = table[(d, o, s)]
            seeds = sorted(set(runs) & set(base))
            cells = [fmt(*interval([runs[k][m] - base[k][m] for k in seeds])) for m in PAIRED]
            lines.append(f'| {s} | ' + ' | '.join(cells) + ' |')
        lines += ['\nProfile (share of solver wall time, mean over seeds; JVP and VJP are nested inside CG and power iteration):\n',
                  '| setting | total s | ' + ' | '.join(p[5:] for p in PROFILE) + ' |', '|---' * (len(PROFILE) + 2) + '|']
        for s in sets:
            runs = table[(d, o, s)]
            tot = np.mean([runs[k]['solver_time'] for k in runs])
            shares = [np.mean([runs[k].get(p, 0) / runs[k]['solver_time'] for k in runs]) for p in PROFILE]
            lines.append(f'| {s} | {tot:.2f} | ' + ' | '.join(f'{x:.0%}' for x in shares) + ' |')
    probe_lines = []
    datasets = sorted({d for d, _ in extra})
    if any(r.get('independent_ensemble_accuracy') is not None for r in extra.values()):
        probe_lines += ['\n#### Probe accuracy context (2 members, fixed probe C=1; test split is small)\n',
                        '| dataset | objective | setting | ensemble minus anchor | ensemble minus independent ensemble |',
                        '|---|---|---|---|---|']
        for d in datasets:
            for o in sorted({o for dd, o, _ in table if dd == d}):
                for s in sorted({s for dd, oo, s in table if dd == d and oo == o}):
                    if s.endswith('jacobi'):
                        continue
                    runs = table[(d, o, s)]
                    a = [runs[k]['ensemble_accuracy'] - extra[(d, k)]['anchor_accuracy'] for k in runs]
                    b = [runs[k]['ensemble_accuracy'] - extra[(d, k)]['independent_ensemble_accuracy'] for k in runs]
                    probe_lines.append(f'| {d} | {o} | {s} | {fmt(*interval(a))} | {fmt(*interval(b))} |')
    return '\n'.join(lines + probe_lines) + '\n'


def cross(pairs, metrics=('accepted_rate', 'heldout_novelty', 'heldout_teacher_mse', 'solver_time',
                          'accepted_per_second', 'ensemble_accuracy'), objective='residual'):
    """Paired differences between (directory, setting) runs and a reference pair, by dataset."""
    (ref_dir, ref_set), others = pairs[0], pairs[1:]
    ref, _ = load(ref_dir)
    lines = [f'| dataset | run (minus {ref_dir.split("/")[-1]} {ref_set}) | ' + ' | '.join(metrics) + ' |',
             '|---' * (len(metrics) + 2) + '|']
    for d in sorted({k[0] for k in ref}):
        base = ref[(d, objective, ref_set)]
        for directory, setting in others:
            other, _ = load(directory)
            runs = other.get((d, objective, setting))
            if not runs:
                continue
            seeds = sorted(set(runs) & set(base))
            cells = [fmt(*interval([runs[k][m] - base[k][m] for k in seeds])) for m in metrics]
            lines.append(f'| {d} | {directory.split("/")[-1]} {setting} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    p.add_argument('--baseline', default='fixed=0.001')
    p.add_argument('--out')
    p.add_argument('--cross', nargs='+', metavar='DIR:SETTING',
                   help='Paired table of DIR:SETTING runs minus directory:baseline')
    a = p.parse_args()
    if a.cross:
        pairs = [(a.directory.rstrip('/'), a.baseline)] + [tuple(x.rsplit(':', 1)) for x in a.cross]
        text = cross(pairs)
        if a.out:
            open(a.out, 'w').write(text)
        print(text)
        return
    text = report(a.directory.rstrip('/'), a.baseline)
    if a.out:
        open(a.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
