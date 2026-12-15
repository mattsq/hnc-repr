"""F4: cross-experiment synthesis tables for round 1 (E1 to E5).

Reads only committed result files under ``results/`` and writes
``results/synthesis/tables.md``.
It trains nothing and imports no torch code.

Usage:
    python -m hnc_repr.experiments.synthesis --results results --out results/synthesis

Conventions
- Probe accuracy differences are in percentage points (fractions x 100).
- An interval is "mean +/- 95% t half-width" across seeds of a paired
  difference, unless a column says "mean" only.
- Every table names the committed file(s) each number comes from.
- "Members" means endpoints added to the anchor, so a 4-member bank is the
  anchor plus 4 blocks, and its duplicated-anchor control is 5 anchor copies.
- Probe types: ``tuned`` is ``evaluation.tuned_probe`` (per-block scaling,
  nested 5-fold C); ``C=1`` is ``probes.probe`` (per-block 1/sqrt(width)
  scaling, fixed C = 1), which rewards duplicated blocks.

The default steering setting shared by E1, E2's main grid, E4 and E5's main
run is step size 0.1, tolerance 1e-4, 10 continuation steps per member, 12 CG
steps, damping 1e-3, 300 pretraining steps, width 64, embedding 16.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = 'step_size=0.1,tolerance=0.0001'
MATCHED_CONFIG = 'step_size=0.2,tolerance=0.01'

PROBES = {
    'E1': 'tuned; single test split (600 synthetic / 86 breast-cancer rows); 5 label draws below full',
    'E2': 'C=1; probe-train + probe-test pooled, 10 stratified 50/50 resplits per seed',
    'E3': 'C=1 logistic / ridge alpha=1, block-scaled; single test split; full labels',
    'E4': 'C=1; single test split; full labels',
    'E5': 'C=1; single test split; 64 labels averaged over 5 draws, and full',
}


# ---------------------------------------------------------------- statistics

def t_interval(values):
    """Mean and 95% t half-width (nan for fewer than 2 values)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float('nan')
    from scipy.stats import t as student_t  # scipy ships with scikit-learn
    return float(v.mean()), float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def from_bounds(cell):
    """[mean, lo, hi, ...] -> (mean, half-width)."""
    return float(cell[0]), float((cell[2] - cell[1]) / 2)


def fmt(cell, scale=100.0, digits=1):
    """Format (mean, half-width) as '+m ± h'; bold when the interval excludes zero."""
    if cell is None:
        return 'n/a'
    m, h = cell
    m, h = m * scale, h * scale
    if math.isnan(h):
        return f'{m:+.{digits}f}'
    text = f'{m:+.{digits}f} ± {h:.{digits}f}'
    return f'**{text}**' if abs(m) > h else text


def sci(x):
    return 'n/a' if x is None else f'{x:.1e}'


# ---------------------------------------------------------------- loaders

def load(path):
    return json.loads(Path(path).read_text())


class Results:
    """Accessors for the committed round 1 results."""

    def __init__(self, root='results'):
        self.root = Path(root)
        self._cache = {}

    def _json(self, rel):
        if rel not in self._cache:
            self._cache[rel] = load(self.root / rel)
        return self._cache[rel]

    # E1 ----------------------------------------------------------------
    E1_SUMMARY = 'e1_h1_sweep/summary.json'

    def e1(self, dataset, contrast, objective, members, budget, metric='accuracy'):
        """E1 paired difference (fraction) for one cell, or None if absent."""
        d = self._json(self.E1_SUMMARY)[dataset]
        key = f'{metric}|{contrast}|{objective}|{members}'
        if key not in d['cells'] or budget not in d['budgets']:
            return None
        return from_bounds(d['cells'][key][d['budgets'].index(budget)])

    # E2 ----------------------------------------------------------------
    E2_SWEEPS = {'10 steps': 'e2_h2_pareto', '40 steps': 'e2_h2_pareto/steps40', 'CG 50': 'e2_h2_pareto/cg50'}

    def e2_row(self, sweep, dataset, method, config, k):
        """One row of an E2 summary.json (values are [mean, half-width])."""
        for r in self._json(f'{self.E2_SWEEPS[sweep]}/summary.json')['summary']:
            if (r['dataset'], r['method'], r['config'], r['k']) == (dataset, method, config, k):
                return r
        return None

    def _e2_units(self, sweep):
        key = ('e2raw', sweep)
        if key not in self._cache:
            units = {}
            for path in sorted((self.root / self.E2_SWEEPS[sweep] / 'raw').glob('*.json')):
                u = load(path)
                units[(u['dataset'], u['seed'], u['method'])] = u
            self._cache[key] = units
        return self._cache[key]

    def e2_value(self, sweep, dataset, seed, method, config, k, metric):
        """Per-seed value: bank accuracy ('full' / 'l64') or a member metric averaged over k members."""
        u = self._e2_units(sweep).get((dataset, seed, method))
        if u is None:
            return None
        for rec in u['records']:
            cfg = ','.join(f'{a}={b:g}' for a, b in sorted(rec['config'].items())) or 'default'
            if method in ('duplicate', 'independent') or cfg == config:
                if metric in ('full', 'l64'):
                    return rec['banks'][str(k)][metric]
                return float(np.mean([m[metric] for m in rec['members'][:k]]))
        return None

    def e2_paired(self, a, b, dataset, k, metric):
        """Paired a - b across seeds; a and b are (sweep, method, config) triples."""
        diffs = []
        for seed in range(5):
            va = self.e2_value(a[0], dataset, seed, a[1], a[2], k, metric)
            vb = self.e2_value(b[0], dataset, seed, b[1], b[2], k, metric)
            if va is not None and vb is not None:
                diffs.append(va - vb)
        return t_interval(diffs) if len(diffs) >= 2 else None

    # E3 ----------------------------------------------------------------
    def e3(self):
        return self._json('e3_benchmark/summary.json')

    # E4 ----------------------------------------------------------------
    def e4_values(self, raw_dir, dataset, run, metric):
        out = {}
        for path in sorted((self.root / 'e4_solver' / raw_dir).glob(f'{dataset}_w64_s*.json')):
            u = load(path)
            if run in u['runs']:
                out[u['seed']] = u['runs'][run]['summary'][metric]
        return out

    def e4_paired(self, a, b, dataset, metric, relative=False):
        """Paired a - b (or a / b - 1 if relative) across seeds; a and b are (raw_dir, run)."""
        va = self.e4_values(*a[:1], dataset, a[1], metric)
        vb = self.e4_values(*b[:1], dataset, b[1], metric)
        seeds = sorted(set(va) & set(vb))
        if relative:
            return t_interval([va[s] / vb[s] - 1 for s in seeds])
        return t_interval([va[s] - vb[s] for s in seeds])

    def e4_mean(self, raw_dir, dataset, run, metric):
        v = self.e4_values(raw_dir, dataset, run, metric)
        return float(np.mean(list(v.values()))) if v else None

    # E5 ----------------------------------------------------------------
    def e5(self, setting, dataset, key):
        """E5 paired difference (fraction) [mean, lo, hi] -> (mean, half-width), or None."""
        p = self._json(f'e5_h3_structured/{setting}/summary.json')[dataset]['paired']
        return from_bounds(p[key]) if key in p else None

    def e5_mean(self, setting, dataset, bank, metric):
        m = self._json(f'e5_h3_structured/{setting}/summary.json')[dataset]['means']
        return m.get(bank, {}).get(metric)


# ---------------------------------------------------------------- tables

def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(lines)


E1_BUDGET = {'64': '64', 'full': 'full'}
E2_BUDGET = {'64': 'l64', 'full': 'full'}
E5_BUDGET = {'64': 'probe_low', 'full': 'probe_full'}


def duplicate_table(R):
    """Duplicated anchor minus anchor, by probe type: the probe artefact."""
    rows = []
    for dataset in ('synthetic', 'breast-cancer'):
        for k in (2, 4):
            for budget in ('64', 'full'):
                e1 = R.e1(dataset, 'duplicated anchor - anchor', 'residual', k, E1_BUDGET[budget])
                r = R.e2_row('10 steps', dataset, 'duplicate', 'default', k)
                e2 = tuple(r[f'gain_vs_anchor_{E2_BUDGET[budget]}']) if r else None
                e5 = R.e5('main', dataset, f'duplicate/m{k} - anchor : {E5_BUDGET[budget]}')
                rows.append([dataset, k, budget, fmt(e1), fmt(e2), fmt(e5)])
    return table(['dataset', 'members', 'labels', 'E1 (tuned)', 'E2 (C=1, resplit pool)',
                  'E5 (C=1, single split)'], rows)


def h1_table(R, dataset, budget):
    """Bank minus anchor / duplicate / independent / wide at the shared default steering setting."""
    rows = []
    for objective in ('residual', 'cka', 'random'):
        for k in (2, 4):
            e1 = [R.e1(dataset, c, objective, k, E1_BUDGET[budget]) for c in
                  ('HNC bank - anchor', 'HNC bank - duplicated anchor', 'HNC bank - independent',
                   'HNC bank - wide anchor')]
            rows.append([objective, k, 'E1', 'tuned'] + [fmt(c) for c in e1])
            r = R.e2_row('10 steps', dataset, objective, DEFAULT_CONFIG, k)
            b = E2_BUDGET[budget]
            dup = R.e2_paired(('10 steps', objective, DEFAULT_CONFIG), ('10 steps', 'duplicate', 'default'),
                              dataset, k, b)
            rows.append([objective, k, 'E2', 'C=1'] + [fmt(tuple(r[f'gain_vs_anchor_{b}'])), fmt(dup),
                                                       fmt(tuple(r[f'diff_vs_indep_{b}'])), 'n/a'])
            s, e = E5_BUDGET[budget], f'{objective}/tol0.0001/m{k}'
            rows.append([objective, k, 'E5', 'C=1'] + [fmt(R.e5('main', dataset, f'{e} - {c} : {s}'))
                                                       for c in ('anchor', 'duplicate', 'independent')] + ['n/a'])
    return table(['objective', 'members', 'source', 'probe', 'bank − anchor', 'bank − duplicated anchor',
                  'bank − independent', 'bank − wide anchor'], rows)


def e3_table(R):
    rows = []
    for r in R.e3():
        m = r['means']
        rows.append([r['dataset'], r['metric'], r['objective'], f"{m['raw']:.3f}", f"{m['anchor']:.3f}",
                     fmt(tuple(r['hnc_minus_anchor']), scale=1, digits=3),
                     fmt(tuple(r['hnc_minus_independent']), scale=1, digits=3),
                     f"{r['hnc_seconds']:.1f} / {r['independent_seconds']:.1f}"])
    return table(['dataset', 'metric', 'objective', 'raw', 'anchor', 'HNC − anchor', 'HNC − independent',
                  'HNC s / indep. s (2 members)'], rows)


def h2_table(R, dataset, budget):
    """E2 at the matched setting (step 0.2, tolerance 1e-2), 4 members, all three sweeps."""
    rows = []
    b = E2_BUDGET[budget]
    for sweep in ('10 steps', '40 steps', 'CG 50'):
        for method in ('logdet', 'residual', 'cka', 'random'):
            r = R.e2_row(sweep, dataset, method, MATCHED_CONFIG, 4)
            if r is None:
                continue
            dup = R.e2_paired((sweep, method, MATCHED_CONFIG), (sweep, 'duplicate', 'default'), dataset, 4, b)
            vs_cka = None if method == 'cka' else R.e2_paired(
                (sweep, method, MATCHED_CONFIG), (sweep, 'cka', MATCHED_CONFIG), dataset, 4, b)
            rows.append([sweep, method, sci(r['heldout_teacher_mse'][0]), fmt(tuple(r[f'gain_vs_anchor_{b}'])),
                         fmt(dup), fmt(vs_cka), fmt(tuple(r[f'diff_vs_indep_{b}'])),
                         f"{r['novelty_out_of_sample'][0]:.3f}"])
    return table(['sweep', 'method', 'held-out MSE', 'gain over anchor', 'minus duplicated anchor', 'minus cka',
                  'minus independent', 'out-of-sample novelty'], rows)


def h2_tuned_table(R):
    """E1 (tuned probe, default setting): bank minus duplicated anchor by objective."""
    rows = []
    for dataset in ('synthetic', 'breast-cancer'):
        for k in (2, 4, 8):
            rows.append([dataset, k] + [
                fmt(R.e1(dataset, 'HNC bank - duplicated anchor', o, k, b))
                for b in ('64', 'full') for o in ('residual', 'cka', 'random')])
    return table(['dataset', 'members', 'residual, 64', 'cka, 64', 'random, 64',
                  'residual, full', 'cka, full', 'random, full'], rows)


def e5_dup_table(R):
    rows = []
    for setting, tol in (('main', '0.0001'), ('main', '0.001'), ('strong', '0.001'), ('cg50', '0.001')):
        for dataset in ('synthetic', 'breast-cancer'):
            rows.append([setting, tol, dataset] + [
                fmt(R.e5(setting, dataset, f'{o}/tol{tol}/m4 - duplicate : probe_full'))
                for o in ('pseudotask', 'residual', 'cka', 'random')] + [
                fmt(R.e5(setting, dataset, 'independent/m4 - duplicate : probe_full'))])
    return table(['setting', 'tolerance', 'dataset', 'pseudotask', 'residual', 'cka', 'random', 'independent'],
                 rows)


def h3_table(R):
    rows = []
    for setting, tol in (('main', '0.0001'), ('main', '0.001'), ('strong', '0.001'), ('cg50', '0.001')):
        for dataset in ('synthetic', 'breast-cancer'):
            for k in (2, 4):
                pre = f'pseudotask/tol{tol}/m{k} - residual : '
                rows.append([setting, tol, dataset, k] + [
                    fmt(R.e5(setting, dataset, pre + m), scale=s, digits=d)
                    for m, s, d in (('probe_low', 100, 1), ('probe_full', 100, 1),
                                    ('pseudo_heldout', 1, 4), ('pseudo_steering', 1, 4))])
    return table(['setting', 'tolerance', 'dataset', 'members', 'probe, 64 (points)', 'probe, full (points)',
                  'held-out pseudo-task loss', 'steering pseudo-task loss (out of sample)'], rows)


def novelty_table(R):
    """In-sample versus out-of-sample residual novelty (E2 summaries; E4 raw)."""
    rows = []
    for dataset in ('synthetic', 'breast-cancer'):
        for sweep in ('10 steps', '40 steps', 'CG 50'):
            for method in ('residual', 'logdet', 'cka', 'independent'):
                cfg = 'default' if method == 'independent' else MATCHED_CONFIG
                r = R.e2_row(sweep, dataset, method, cfg, 4)
                if r is None or (method == 'independent' and sweep != '10 steps'):
                    continue
                i, o, h = (r[f'novelty_{x}'][0] for x in ('in_sample', 'out_of_sample', 'holdout_only'))
                rows.append([dataset, 'E2', sweep, method, f'{i:.4f}', f'{o:.4f}', f'{h:.4f}', f'{i / o:.2f}'])
        for raw, cg in (('raw_w64', 12), ('raw_cg50', 50)):
            i = R.e4_mean(raw, dataset, 'residual|fixed=0.001', 'insample_novelty')
            h = R.e4_mean(raw, dataset, 'residual|fixed=0.001', 'heldout_novelty')
            rows.append([dataset, 'E4', f'CG {cg}, 2 members', 'residual', f'{i:.4f}', 'n/a', f'{h:.4f}',
                         f'{i / h:.2f} (in / hold-out)'])
    return table(['dataset', 'source', 'sweep', 'method', 'in-sample', 'out-of-sample', 'hold-out only',
                  'in / out'], rows)


def cg_table(R):
    """CG 50 minus CG 12, paired by seed, in E4 and in E2 at the same nominal settings."""
    rows = []
    for dataset in ('synthetic', 'breast-cancer'):
        a, b = ('raw_cg50', 'residual|fixed=0.001'), ('raw_w64', 'residual|fixed=0.001')
        rows.append([dataset, 'E4', 'residual', '0.1 / 1e-4', 2,
                     fmt(R.e4_paired(a, b, dataset, 'heldout_teacher_mse', relative=True), digits=0),
                     fmt(R.e4_paired(a, b, dataset, 'heldout_novelty', relative=True), digits=0), 'n/a',
                     f"{R.e4_mean(*b[:1], dataset, b[1], 'cg_relative_residual'):.2f} → "
                     f"{R.e4_mean(*a[:1], dataset, a[1], 'cg_relative_residual'):.2f}"])
        for method in ('residual', 'logdet'):
            for step, tol in (('0.1', '0.0001'), ('0.1', '0.01'), ('0.2', '0.0001'), ('0.2', '0.01')):
                cfg = f'step_size={step},tolerance={tol}'
                for k in (2, 4):
                    pa, pb = ('CG 50', method, cfg), ('10 steps', method, cfg)
                    drift = rel_paired(R, pa, pb, dataset, k, 'heldout_teacher_mse')
                    nov = rel_paired(R, pa, pb, dataset, k, 'novelty_holdout_only')
                    gain = R.e2_paired(pa, pb, dataset, k, 'full')
                    rows.append([dataset, 'E2', method, f"{step} / {float(tol):.0e}".replace('e-0', 'e-'), k,
                                 fmt(drift, digits=0), fmt(nov, digits=0), fmt(gain), 'not logged'])
    return table(['dataset', 'source', 'objective', 'step / tolerance', 'members',
                  'held-out drift change (%)', 'hold-out novelty change (%)', 'probe gain change, full (points)',
                  'CG relative residual, mean of per-seed medians (12 → 50)'], rows)


def rel_paired(R, a, b, dataset, k, metric):
    vals = []
    for seed in range(5):
        va = R.e2_value(a[0], dataset, seed, a[1], a[2], k, metric)
        vb = R.e2_value(b[0], dataset, seed, b[1], b[2], k, metric)
        if va is not None and vb:
            vals.append(va / vb - 1)
    return t_interval(vals) if len(vals) >= 2 else None


def build(results='results'):
    """Return the markdown text of tables.md."""
    R = Results(results)
    out = ['# Round 1 synthesis tables (generated)',
           '',
           'Generated by `python -m hnc_repr.experiments.synthesis` from committed files under `results/`; '
           'no new training runs. Accuracy differences are percentage points, shown as mean ± 95% t half-width '
           'of the paired per-seed difference (5 seeds for E1, E2 and E4; 10 seeds for E5). **Bold** means the '
           'interval excludes zero. No correction for multiple comparisons. "Members" counts endpoints added to '
           'the anchor. "n/a" means the source did not measure that cell.',
           '',
           '## Probe types',
           '',
           table(['source', 'probe'], [[k, v] for k, v in PROBES.items()]),
           '',
           '`C=1` is `probes.probe` (per-block 1/√width scaling, fixed C = 1). It rewards repeated blocks, so '
           'every "bank − anchor" number with `C=1` mixes representation with regularisation strength; read it '
           'against the duplicated-anchor column. `tuned` is `evaluation.tuned_probe` (same block scaling, C '
           'chosen by nested 5-fold validation).',
           '',
           '## T0. Probe artefact: duplicated anchor minus anchor',
           '',
           'Sources: `e1_h1_sweep/summary.json` (cells "duplicated anchor - anchor"), '
           '`e2_h2_pareto/summary.json` (method `duplicate`), `e5_h3_structured/main/summary.json` '
           '("duplicate/m* - anchor").',
           '',
           duplicate_table(R),
           '']
    for dataset in ('synthetic', 'breast-cancer'):
        for budget in ('64', 'full'):
            out += [f'## T1. H1 at the shared default setting: {dataset}, {budget} labels',
                    '',
                    'Step 0.1, tolerance 1e-4, 10 steps per member, 12 CG steps, in all three sources. '
                    'Sources: `e1_h1_sweep/summary.json`; `e2_h2_pareto/summary.json` and `e2_h2_pareto/raw/` '
                    f'(config `{DEFAULT_CONFIG}`; the duplicate column is paired from raw); '
                    '`e5_h3_structured/main/summary.json` (tol 1e-4).',
                    '',
                    h1_table(R, dataset, budget),
                    '']
    out += ['## T2. H1 on the eight E3 tables (C=1, full labels, 2 members, default setting)',
            '',
            'Source: `e3_benchmark/summary.json`. Differences are in the native metric (accuracy or R²), '
            'not points. No duplicated-anchor control was run in E3.',
            '',
            e3_table(R),
            '',
            '## T3. H2 at the matched setting (step 0.2, tolerance 1e-2), 4 members, C=1 probe',
            '']
    for dataset in ('synthetic', 'breast-cancer'):
        for budget in ('full', '64'):
            out += [f'### {dataset}, {budget} labels',
                    '',
                    f'Sources: `e2_h2_pareto/{{,steps40/,cg50/}}summary.json` (config `{MATCHED_CONFIG}`); the '
                    '"minus duplicated anchor" and "minus cka" columns are paired from the matching `raw/` '
                    'directories. Held-out MSE is the mean over members; novelty is out of sample.',
                    '',
                    h2_table(R, dataset, budget),
                    '']
    out += ['## T4. H2 with the tuned probe: E1 bank minus duplicated anchor (default setting)',
            '',
            'Source: `e1_h1_sweep/summary.json` (cells "HNC bank - duplicated anchor").',
            '',
            h2_tuned_table(R),
            '',
            '## T5. H2 and H3 against the duplicated anchor in E5 (C=1, full labels, 4 members)',
            '',
            'Source: `e5_h3_structured/{main,strong,cg50}/summary.json` ("... - duplicate : probe_full").',
            '',
            e5_dup_table(R),
            '',
            '## T6. H3: pseudo-task minus residual (E5)',
            '',
            'Source: `e5_h3_structured/{main,strong,cg50}/summary.json` ("pseudotask/... - residual"). '
            'Probe columns in points (positive favours pseudo-task); loss columns are normalised MSE '
            '(negative favours pseudo-task).',
            '',
            h3_table(R),
            '',
            '## T7. In-sample versus out-of-sample residual novelty',
            '',
            'Sources: `e2_h2_pareto/{,steps40/,cg50/}summary.json` (4 members, config '
            f'`{MATCHED_CONFIG}`); `e4_solver/raw_w64/` and `e4_solver/raw_cg50/` (run '
            '`residual|fixed=0.001`, mean over seeds). E2 out-of-sample rows are the pretraining pool plus the '
            'source hold-out; "hold-out only" is the source hold-out, which is the set E4 calls held-out.',
            '',
            novelty_table(R),
            '',
            '## T8. The CG conflict: 50 minus 12 CG steps, paired by seed',
            '',
            'Sources: `e4_solver/raw_cg50/` minus `e4_solver/raw_w64/` (run `residual|fixed=0.001`); '
            '`e2_h2_pareto/cg50/raw/` minus `e2_h2_pareto/raw/` at the same config. Changes in drift and '
            'novelty are relative (CG 50 / CG 12 − 1, in %). Novelty is residual novelty on the source hold-out '
            'rows in both. E4 builds 2 members and E2 builds 4 (the 2-member bank is a prefix). This table '
            'lines the numbers up; it does not resolve the conflict (that is F1).',
            '',
            cg_table(R),
            '']
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/synthesis')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tables.md').write_text(build(args.results))
    print(f'wrote {out / "tables.md"}')


if __name__ == '__main__':
    main()
