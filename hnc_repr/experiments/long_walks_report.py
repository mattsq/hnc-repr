"""K4 analysis: trajectories, independent-model calibration, acceptance-rule and probe comparisons.

Reads ``<out>/raw/*.json`` written by ``long_walks`` and writes
``summary.json``, ``tables.md`` and trajectory figures to ``<out>``.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ('heldout_teacher_mse', 'reconstruction_mse', 'mask_auroc', 'cka', 'affine_r2',
           'affine_r2_reverse', 'novelty_vs_anchor', 'rel_embedding_change', 'rel_weight_change',
           'invisible_variance_share', 'dz_share_anchor_weakest')


def ci95(values):
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float('nan'), float('nan')
    if len(v) < 2:
        return float(v.mean()), float('nan')
    from scipy.stats import t as student_t
    return float(v.mean()), float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def _flat(rec):
    out = {k: rec.get(k) for k in METRICS}
    dec = rec['decoder']
    sv = dec['singular_values']
    out.update(decoder_min_sv=sv[-1], decoder_max_sv=sv[0], decoder_min_over_max=sv[-1] / sv[0],
               decoder_effective_rank=dec['effective_rank'], decoder_weak_count=dec['weak_count'])
    for k in ('accepted', 'window_steps', 'objective_decreased', 'backtracks', 'mean_step_size',
              'mean_cg_residual', 'max_cg_residual', 'mean_damping', 'top_eigenvalue', 'wall_time',
              'cumulative_accepted', 'cumulative_objective_decreased', 'cumulative_backtracks'):
        out[k] = rec.get(k)
    return out


def load(out):
    raw = Path(out) / 'raw'
    cal = [json.loads(p.read_text()) for p in sorted(raw.glob('calibration_*.json'))]
    walks = [json.loads(p.read_text()) for p in sorted(raw.glob('walk_*.json'))]
    return cal, walks


def calibration_summary(cal):
    by = defaultdict(list)
    for c in cal:
        by[c['setup']].append(c)
    out = {}
    for setup, cs in by.items():
        anchor_pairs = defaultdict(list)
        all_pairs = defaultdict(list)
        for c in cs:
            for p in c['pairs']:
                for k in ('cka', 'affine_r2', 'affine_r2_reverse'):
                    all_pairs[k].append(p[k])
                    if p['i'] == 0:
                        anchor_pairs[k].append(p[k])
        out[setup] = dict(
            seeds=len(cs),
            all_pairs={k: dict(min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)))
                       for k, v in all_pairs.items()},
            anchor_pairs={k: dict(min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)))
                          for k, v in anchor_pairs.items()},
            per_seed_anchor_min_cka={c['seed']: min(p['cka'] for p in c['pairs'] if p['i'] == 0)
                                     for c in cs},
            per_seed_anchor_min_r2={c['seed']: min(p['affine_r2'] for p in c['pairs'] if p['i'] == 0)
                                    for c in cs},
            independent_teacher_mse=float(np.mean([np.mean(c['independent_teacher_mse']) for c in cs])),
            anchor_decoder_min_over_max=float(np.mean(
                [c['anchors'][0]['decoder']['singular_values'][-1]
                 / c['anchors'][0]['decoder']['singular_values'][0] for c in cs])),
            anchor_reconstruction_mse=float(np.mean([c['anchors'][0]['reconstruction_mse'] for c in cs])),
            anchor_mask_auroc=float(np.mean([c['anchors'][0]['mask_auroc'] for c in cs])),
            probe_independent_gain={b: ci95([c['probe']['anchor_plus_independent'][0][b]
                                             - c['probe']['anchor'][b] for c in cs])
                                    for b in ('full', 'l64')},
            probe_raw_minus_anchor={b: ci95([c['probe']['raw'][b] - c['probe']['anchor'][b] for c in cs])
                                    for b in ('full', 'l64')},
            pretrain_wall_time=float(np.mean([c['pretrain_wall_time'][0] for c in cs])))
    return out


def trajectories(walks):
    """setup -> label -> step -> metric -> list over seeds."""
    tr = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for w in walks:
        for rec in w['records']:
            for k, v in _flat(rec).items():
                tr[w['setup']][w['label']][rec['step']][k].append(v)
    return tr


def crossing(walks, cal):
    """First checkpoint step where member-vs-anchor CKA (and affine R2) falls below the
    least similar independent anchor of the same seed; None if never."""
    ref = {(c['setup'], c['seed']): (min(p['cka'] for p in c['pairs'] if p['i'] == 0),
                                    min(p['affine_r2'] for p in c['pairs'] if p['i'] == 0))
           for c in cal}
    out = defaultdict(lambda: defaultdict(dict))
    for w in walks:
        cka_ref, r2_ref = ref[(w['setup'], w['seed'])]
        first_cka = next((r['step'] for r in w['records'] if r['cka'] < cka_ref), None)
        first_r2 = next((r['step'] for r in w['records'] if r['affine_r2'] < r2_ref), None)
        out[w['setup']][w['label']][w['seed']] = dict(cka=first_cka, affine_r2=first_r2,
                                                      stop=w['stop'], steps_run=w['steps_run'])
    return out


def _final(w):
    return w['records'][-1]


def acceptance_comparison(walks):
    """Paired drift-minus-objective acceptance differences at each walk's last common checkpoint."""
    idx = {(w['setup'], w['seed'], w['label']): w for w in walks}
    out = defaultdict(dict)
    for (setup, seed, label), w in idx.items():
        if '_drift_' not in label or label.startswith('random'):
            continue
        other = idx.get((setup, seed, label.replace('_drift_', '_objective_')))
        if other is None:
            continue
        steps = {r['step'] for r in w['records']} & {r['step'] for r in other['records']}
        s = max(steps)
        a = next(r for r in w['records'] if r['step'] == s)
        b = next(r for r in other['records'] if r['step'] == s)
        key = label.replace('_drift_', '_')
        d = out[setup].setdefault(key, defaultdict(list))
        d['step'].append(s)
        for k in ('cka', 'affine_r2', 'novelty_vs_anchor', 'rel_embedding_change',
                  'heldout_teacher_mse'):
            d[k].append(a[k] - b[k])
        d['drift_decreased'].append(a['cumulative_objective_decreased'])
        d['objective_rule_backtracks'].append(b['cumulative_backtracks'])
        d['drift_rule_backtracks'].append(a['cumulative_backtracks'])
        d['objective_rule_accepted'].append(b['cumulative_accepted'] / s)
        d['drift_rule_accepted'].append(a['cumulative_accepted'] / s)
        for bud in ('full', 'l64'):
            pa = a.get('probe') or {}
            pb = b.get('probe') or {}
            if bud in pa and bud in pb:
                d[f'probe_{bud}'].append(pa[bud] - pb[bud])
    res = {}
    for setup, keys in out.items():
        res[setup] = {k: {m: (ci95(v) if m not in ('step',) else sorted(set(v))) for m, v in d.items()}
                      for k, d in keys.items()}
    return res


def probe_comparison(walks):
    """Per probe checkpoint: (anchor + member) - anchor, and steered - random walk at the same
    step and solver, paired over seeds."""
    idx = {(w['setup'], w['seed'], w['label']): w for w in walks}
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for (setup, seed, label), w in idx.items():
        base = w['records'][0]['probe']
        solver = label.split('_')[-1]
        rnd = idx.get((setup, seed, f'random_na_{solver}'))
        rprobe = {r['step']: r['probe'] for r in rnd['records'] if 'probe' in r} if rnd else {}
        for r in w['records'][1:]:
            if 'probe' not in r:
                continue
            for bud in ('full', 'l64'):
                cell = out[setup][label][r['step']]
                cell[f'gain_{bud}'].append(r['probe'][bud] - base[bud])
                if r['step'] in rprobe and not label.startswith('random'):
                    cell[f'vs_random_{bud}'].append(r['probe'][bud] - rprobe[r['step']][bud])
    return {s: {l: {st: {k: ci95(v) for k, v in c.items()} for st, c in sorted(steps.items())}
                for l, steps in labs.items()} for s, labs in out.items()}


def mean_traj(tr):
    return {s: {l: {st: {k: (float(np.nanmean([x for x in v if x is not None]))
                             if any(x is not None for x in v) else None, len(v))
                         for k, v in m.items()} for st, m in sorted(steps.items())}
                for l, steps in labs.items()} for s, labs in tr.items()}


# ------------------------------------------------------------------ figures and tables

def figures(mt, cal_sum, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = (('cka', 'linear CKA vs anchor'), ('affine_r2', 'affine R² of member on anchor'),
              ('heldout_teacher_mse', 'held-out teacher MSE'),
              ('invisible_variance_share', 'output-invisible variance share'))
    for setup, labs in mt.items():
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4))
        for ax, (key, title) in zip(axes, panels):
            for label in sorted(labs):
                steps = [s for s in labs[label] if s > 0]
                vals = [labs[label][s][key][0] for s in steps]
                style = '--' if 'rel' in label else '-'
                ax.plot(steps, vals, style, marker='.', label=label)
            if key in ('cka', 'affine_r2') and setup in cal_sum:
                c = cal_sum[setup]['anchor_pairs'][key]
                ax.axhspan(c['min'], c['max'], color='0.85', zorder=0, label='independent anchors')
            ax.set_xscale('log')
            if key == 'heldout_teacher_mse':
                ax.set_yscale('log')
            ax.set_title(title, fontsize=9)
            ax.set_xlabel('continuation step')
        axes[0].legend(fontsize=6)
        fig.suptitle(setup, fontsize=10)
        fig.tight_layout()
        fig.savefig(Path(out) / f'trajectory_{setup}.png', dpi=110)
        plt.close(fig)


def _f(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'n/a'
    if abs(x) < 1e-2 and x != 0:
        return f'{x:.1e}'
    return f'{x:.{d}f}'


def _ci(c, scale=100, d=1):
    m, h = c
    if not math.isfinite(m):
        return 'n/a'
    return f'{m * scale:+.{d}f} ± {h * scale:.{d}f}' if math.isfinite(h) else f'{m * scale:+.{d}f}'


def tables(summary):
    lines = []
    cal = summary['calibration']
    lines.append('## Independent-anchor calibration (5 anchors per seed, 10 pairs, held-out rows)\n')
    lines.append('| setup | CKA min / median / max | affine R² min / median / max | anchor-pair CKA min | '
                 'independent teacher MSE | anchor decoder σmin/σmax |')
    lines.append('|---|---|---|---|---|---|')
    for s, c in cal.items():
        a, r = c['all_pairs']['cka'], c['all_pairs']['affine_r2']
        lines.append(f"| {s} | {a['min']:.3f} / {a['median']:.3f} / {a['max']:.3f} | "
                     f"{r['min']:.3f} / {r['median']:.3f} / {r['max']:.3f} | "
                     f"{c['anchor_pairs']['cka']['min']:.3f} | {_f(c['independent_teacher_mse'])} | "
                     f"{c['anchor_decoder_min_over_max']:.3f} |")
    for setup, labs in summary['trajectory'].items():
        lines.append(f'\n## Trajectories: {setup} (mean over seeds)\n')
        lines.append('| walk | step | n | held-out MSE | recon MSE | mask AUROC | CKA | affine R² | '
                     'novelty | Δz/z | Δθ/θ | σmin/σmax | eff. rank | invisible share | Δz on weakest | '
                     'accepted | obj. decreased | backtracks | CG resid | wall s |')
        lines.append('|' + '---|' * 20)
        for label in sorted(labs):
            for step, m in labs[label].items():
                if step == 0:
                    continue
                g = lambda k: m[k][0]  # noqa: E731
                lines.append(
                    f"| {label} | {step} | {m['cka'][1]} | {_f(g('heldout_teacher_mse'))} | "
                    f"{_f(g('reconstruction_mse'))} | {_f(g('mask_auroc'))} | {_f(g('cka'))} | "
                    f"{_f(g('affine_r2'))} | {_f(g('novelty_vs_anchor'))} | {_f(g('rel_embedding_change'))} | "
                    f"{_f(g('rel_weight_change'))} | {_f(g('decoder_min_over_max'))} | "
                    f"{_f(g('decoder_effective_rank'), 2)} | {_f(g('invisible_variance_share'))} | "
                    f"{_f(g('dz_share_anchor_weakest'))} | {_f(g('accepted'), 1)}/{_f(g('window_steps'), 0)} | "
                    f"{_f(g('objective_decreased'), 1)} | {_f(g('backtracks'), 1)} | "
                    f"{_f(g('mean_cg_residual'))} | {_f(g('wall_time'), 0)} |")
    lines.append('\n## First checkpoint below the least similar independent anchor (per seed)\n')
    lines.append('| setup | walk | CKA crossing | affine R² crossing | stop | steps run |')
    lines.append('|---|---|---|---|---|---|')
    for setup, labs in summary['crossing'].items():
        for label in sorted(labs):
            seeds = labs[label]
            ks = sorted(seeds)
            lines.append(f"| {setup} | {label} | {', '.join(str(seeds[k]['cka']) for k in ks)} | "
                         f"{', '.join(str(seeds[k]['affine_r2']) for k in ks)} | "
                         f"{', '.join(seeds[k]['stop'] for k in ks)} | "
                         f"{', '.join(str(seeds[k]['steps_run']) for k in ks)} |")
    lines.append('\n## Acceptance rule: drift minus objective, paired over seeds, at the last common checkpoint\n')
    lines.append('| setup | walk | step | ΔCKA | Δaffine R² | Δnovelty | Δ held-out MSE | '
                 'accepted (obj / drift) | drift-rule steps that lowered the objective | '
                 'backtracks (obj / drift) | Δprobe full | Δprobe 64 |')
    lines.append('|' + '---|' * 12)
    for setup, keys in summary['acceptance'].items():
        for k, d in sorted(keys.items()):
            lines.append(
                f"| {setup} | {k} | {d['step']} | {_ci(d['cka'], 1, 3)} | {_ci(d['affine_r2'], 1, 3)} | "
                f"{_ci(d['novelty_vs_anchor'], 1, 3)} | {_ci(d['heldout_teacher_mse'], 1e3, 2)}e-3 | "
                f"{d['objective_rule_accepted'][0]:.3f} / {d['drift_rule_accepted'][0]:.3f} | "
                f"{d['drift_decreased'][0]:.0f} | {d['objective_rule_backtracks'][0]:.0f} / "
                f"{d['drift_rule_backtracks'][0]:.0f} | "
                f"{_ci(d.get('probe_full', (float('nan'),) * 2))} | {_ci(d.get('probe_l64', (float('nan'),) * 2))} |")
    lines.append('\n## Probes: (anchor + member) minus anchor, and steered minus random walk (points, paired)\n')
    lines.append('| setup | walk | step | gain full | gain 64 | vs random full | vs random 64 |')
    lines.append('|---|---|---|---|---|---|---|')
    nan2 = (float('nan'), float('nan'))
    for setup, labs in summary['probe'].items():
        for label in sorted(labs):
            for step, c in labs[label].items():
                lines.append(f"| {setup} | {label} | {step} | {_ci(c['gain_full'])} | {_ci(c['gain_l64'])} | "
                             f"{_ci(c.get('vs_random_full', nan2))} | {_ci(c.get('vs_random_l64', nan2))} |")
    lines.append('\nReference, anchor + one independent anchor minus anchor (points): ' + '; '.join(
        f"{s}: full {_ci(c['probe_independent_gain']['full'])}, 64 {_ci(c['probe_independent_gain']['l64'])}"
        for s, c in cal.items()))
    lines.append('\nRaw linear minus anchor (points): ' + '; '.join(
        f"{s}: full {_ci(c['probe_raw_minus_anchor']['full'])}, 64 {_ci(c['probe_raw_minus_anchor']['l64'])}"
        for s, c in cal.items()))
    return '\n'.join(lines) + '\n'


def analyze(out):
    out = Path(out)
    cal, walks = load(out)
    cal_sum = calibration_summary(cal)
    mt = mean_traj(trajectories(walks))
    summary = dict(calibration=cal_sum, trajectory=mt, crossing=crossing(walks, cal),
                   acceptance=acceptance_comparison(walks), probe=probe_comparison(walks),
                   walks=len(walks))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    (out / 'tables.md').write_text(tables(summary))
    figures(mt, cal_sum, out)
    return summary
