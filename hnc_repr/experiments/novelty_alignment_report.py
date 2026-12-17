"""Tables and figures for the novelty-alignment experiment (reads ``raw/*.json``)."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

SETUP_ORDER = ('small-synthetic', 'strong-synthetic', 'strong-adult', 'k2-world')
WALK_ORDER = ('residual', 'random', 'label', 'recon_resid', 'readout_s2', 'oracle')
# Task groups used for "relevant vs not" summaries.
GROUPS = {
    'small-synthetic': {'label-relevant': ('label', 'x0x1', 'sin_x2', 'x3'),
                        'label-irrelevant': ('x4x5', 'x4sq')},
    'strong-synthetic': {'label-relevant': ('label', 'x0x1', 'sin_x2', 'x3'),
                         'label-irrelevant': ('x4x5', 'x4sq')},
    'strong-adult': {'label': ('label',), 'other': ('sex', 'married', 'age', 'log_fnlwgt')},
    'k2-world': {'preserved': ('s1',), 'discarded': ('s2', 's3', 's4', 's2s3')},
}
# Default slots 1-3 of the dataviz reference palette (validated on white).
COLORS = ('#257de0', '#f47230', '#00b894')
GREY = '#666666'


def _ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float('nan'), float('nan'), 0
    if len(v) == 1:
        return float(v[0]), float('nan'), 1
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))), len(v)


def _fmt(m, h, scale=1.0, digits=3):
    if not np.isfinite(m):
        return '–'
    if not np.isfinite(h):
        return f'{m * scale:.{digits}f}'
    return f'{m * scale:.{digits}f} ± {h * scale:.{digits}f}'


def load(out):
    runs = [json.loads(p.read_text()) for p in sorted((Path(out) / 'raw').glob('*.json'))]
    rows = []
    for r in runs:
        setup, seed = r['setup'], r['seed']
        drift = {}
        if r['arm'] == 'tables':
            for w, recs in r['walk_records'].items():
                for rec in recs:
                    drift[(w, rec['step'])] = rec['heldout_teacher_mse']
        else:
            for w, info in r['walk_info'].items():
                for c in info['checkpoints']:
                    drift[(w, c['step'])] = c['heldout_drift']
        for label, tasks in r['members'].items():
            if '@' in label:
                walk, step = label.split('@')
                step = int(step)
            else:
                walk, step = 'independent', None
            for task, v in tasks.items():
                rows.append(dict(setup=setup, seed=seed, walk=walk, step=step, task=task,
                                 drift=drift.get((walk, step)),
                                 r2=v['heldout_affine_r2'],
                                 excess=v['resid_excess'], z=v['resid_z'],
                                 align=v['resid_alignment'],
                                 perp_excess=v['resid_perp_excess'],
                                 rbf_excess=v.get('resid_rbf_excess'), rbf_z=v.get('resid_rbf_z'),
                                 white_excess=v.get('resid_white_excess'),
                                 member_excess=v['member_excess'],
                                 anchor_excess=v['anchor_excess'], anchor_align=v['anchor_alignment'],
                                 member_minus_anchor=v['member_alignment'] - v['anchor_alignment'],
                                 gain_full=v['probe_gain']['full'] * 100,
                                 gain_64=v['probe_gain']['l64'] * 100,
                                 anchor_full=r['anchor_probe'][task]['full'] * 100,
                                 anchor_64=r['anchor_probe'][task]['l64'] * 100))
    return runs, rows


def _sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def _steps(rows, setup, walk):
    return sorted({r['step'] for r in rows if r['setup'] == setup and r['walk'] == walk})


def _tasks(runs, setup):
    for r in runs:
        if r['setup'] == setup:
            return list(r['tasks'])
    return []


def _walks(rows, setup):
    present = {r['walk'] for r in rows if r['setup'] == setup}
    return [w for w in WALK_ORDER if w in present]


def spearman_within_task(rows, x, y):
    """Mean over tasks of the Spearman correlation between ``x`` and ``y`` across members."""
    out = []
    for task in sorted({r['task'] for r in rows}):
        sub = [r for r in rows if r['task'] == task and r[x] is not None and r[y] is not None]
        if len(sub) < 5:
            continue
        rho = stats.spearmanr([r[x] for r in sub], [r[y] for r in sub]).statistic
        if np.isfinite(rho):
            out.append(rho)
    return float(np.mean(out)) if out else float('nan'), len(out)


def analyze(out):
    out = Path(out)
    runs, rows = load(out)
    setups = [s for s in SETUP_ORDER if any(r['setup'] == s for r in rows)]
    md = ['# Novelty alignment: tables', '',
          'Values are means over seeds with 95 % t-intervals (3 seeds). "excess" is the residual '
          'kernel\'s centred alignment minus its permutation-null mean (linear kernel, held-out rows); '
          '"z" divides by the null SD. Probe gain is (anchor + member) minus anchor in points '
          '(accuracy for classification tasks, R² x 100 for regression), ridge probes, 5 resplits.', '']
    summary = {'setups': {}}
    for setup in setups:
        tasks = _tasks(runs, setup)
        summary['setups'][setup] = {'tasks': tasks}
        md += [f'## {setup}', '']
        # Reference: anchor alignment and the anchor's own probe score.
        md += ['### Anchor reference', '',
               '| task | note | anchor alignment | anchor excess | anchor probe full | anchor probe 64 |',
               '|---|---|---|---|---|---|']
        note = next(r['tasks'] for r in runs if r['setup'] == setup)
        for t in tasks:
            sub = _sel(rows, setup=setup, walk='independent', task=t)
            md.append(f'| {t} | {note[t]["note"]} | {_fmt(*_ci([r["anchor_align"] for r in sub])[:2])} | '
                      f'{_fmt(*_ci([r["anchor_excess"] for r in sub])[:2])} | '
                      f'{_fmt(*_ci([r["anchor_full"] for r in sub])[:2], digits=1)} | '
                      f'{_fmt(*_ci([r["anchor_64"] for r in sub])[:2], digits=1)} |')
        md.append('')
        # Per walk x step: residual excess alignment per task.
        for metric, title, digits in (('excess', 'Residual alignment excess (linear kernel)', 3),
                                      ('white_excess', 'Residual subspace alignment excess (whitened kernel)', 3),
                                      ('z', 'Residual alignment z', 1),
                                      ('member_minus_anchor', 'Whole-member alignment minus anchor alignment (linear kernel)', 3),
                                      ('gain_full', 'Probe gain, full labels (points)', 1),
                                      ('gain_64', 'Probe gain, 64 labels (points)', 1)):
            md += [f'### {title}', '',
                   '| walk | step | drift | affine R² | ' + ' | '.join(tasks) + ' |',
                   '|---|---|---|---|' + '---|' * len(tasks)]
            for walk in _walks(rows, setup) + ['independent']:
                for step in (_steps(rows, setup, walk) if walk != 'independent' else [None]):
                    sub = _sel(rows, setup=setup, walk=walk, step=step)
                    if not sub:
                        continue
                    d = _ci([r['drift'] for r in sub if r['task'] == tasks[0]])[0]
                    r2 = _ci([r['r2'] for r in sub if r['task'] == tasks[0]])[0]
                    cells = [_fmt(*_ci([r[metric] for r in sub if r['task'] == t])[:2], digits=digits)
                             for t in tasks]
                    md.append(f'| {walk} | {step if step is not None else "–"} | '
                              f'{d:.1e} | {r2:.2f} | ' + ' | '.join(cells) + ' |'
                              if np.isfinite(d) else
                              f'| {walk} | – | – | {r2:.2f} | ' + ' | '.join(cells) + ' |')
            md.append('')
        # Group summaries: sum of excess alignment over task groups by step.
        groups = GROUPS[setup]
        gsum = {}
        for walk in _walks(rows, setup):
            for step in _steps(rows, setup, walk):
                for g, members in groups.items():
                    per_seed = []
                    for seed in sorted({r['seed'] for r in rows if r['setup'] == setup}):
                        sub = [r['excess'] for r in _sel(rows, setup=setup, walk=walk, step=step, seed=seed)
                               if r['task'] in members]
                        if sub:
                            per_seed.append(float(np.mean(sub)))
                    gsum[(walk, step, g)] = _ci(per_seed)
        md += ['### Mean residual alignment excess by task group', '',
               '| walk | step | ' + ' | '.join(groups) + ' |', '|---|---|' + '---|' * len(groups)]
        for walk in _walks(rows, setup):
            for step in _steps(rows, setup, walk):
                md.append(f'| {walk} | {step} | ' + ' | '.join(
                    _fmt(*gsum[(walk, step, g)][:2]) for g in groups) + ' |')
        md.append('')
        # Peak steps: alignment vs probe gain, per walk and task.
        peaks = {}
        md += ['### Step of the peak (mean over seeds)', '',
               '| walk | task | peak alignment excess (step) | peak gain full (step) | '
               'Spearman(step, excess) | Spearman(step, gain full) |', '|---|---|---|---|---|---|']
        for walk in _walks(rows, setup):
            steps = _steps(rows, setup, walk)
            for t in tasks:
                ex = [_ci([r['excess'] for r in _sel(rows, setup=setup, walk=walk, step=s, task=t)])[0]
                      for s in steps]
                gf = [_ci([r['gain_full'] for r in _sel(rows, setup=setup, walk=walk, step=s, task=t)])[0]
                      for s in steps]
                i, j = int(np.nanargmax(ex)), int(np.nanargmax(gf))
                rs_e = stats.spearmanr(steps, ex).statistic
                rs_g = stats.spearmanr(steps, gf).statistic
                peaks[f'{walk}/{t}'] = dict(align_peak_step=steps[i], align_peak=ex[i],
                                            gain_peak_step=steps[j], gain_peak=gf[j],
                                            spearman_step_align=rs_e, spearman_step_gain=rs_g,
                                            align_by_step=dict(zip(map(str, steps), ex)),
                                            gain_by_step=dict(zip(map(str, steps), gf)))
                md.append(f'| {walk} | {t} | {ex[i]:.3f} ({steps[i]}) | {gf[j]:+.1f} ({steps[j]}) | '
                          f'{rs_e:+.2f} | {rs_g:+.2f} |')
        md.append('')
        # Correlation of alignment with probe gain across members (within task, pooled walks).
        corr = {}
        members = [r for r in rows if r['setup'] == setup]
        md += ['### Does alignment predict probe gain? (Spearman across members, mean over tasks)', '',
               'Members: every walk checkpoint and the independent anchors, all seeds. '
               '"novelty" is 1 - held-out affine R², the magnitude measure used before.', '',
               '| predictor | gain full | gain 64 |', '|---|---|---|']
        for r in members:
            r['novelty'] = 1 - r['r2']
            r['aligned_novelty'] = r['excess'] * r['novelty']
        for x, name in (('excess', 'residual alignment excess (linear)'),
                        ('z', 'residual alignment z (linear)'),
                        ('rbf_excess', 'residual alignment excess (RBF)'),
                        ('white_excess', 'residual subspace alignment excess (whitened)'),
                        ('perp_excess', 'residual alignment with anchor-residualised target'),
                        ('member_excess', 'whole-member alignment excess'),
                        ('novelty', 'novelty magnitude (1 - affine R²)'),
                        ('aligned_novelty', 'excess x novelty')):
            a, n = spearman_within_task(members, x, 'gain_full')
            b, _ = spearman_within_task(members, x, 'gain_64')
            corr[x] = dict(full=a, l64=b, tasks=n)
            md.append(f'| {name} | {a:+.2f} | {b:+.2f} |')
        md.append('')
        summary['setups'][setup].update(peaks=peaks, correlations=corr,
                                        groups={f'{w}/{s}/{g}': v[0] for (w, s, g), v in gsum.items()})
    (out / 'tables.md').write_text('\n'.join(md) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    _figures(out, rows, runs, setups)
    print('\n'.join(md))


def _figures(out, rows, runs, setups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666'})
    main_walk = {s: 'residual' if 'residual' in _walks(rows, s) else _walks(rows, s)[0]
                 for s in setups}
    fig, axes = plt.subplots(3, len(setups), figsize=(3.3 * len(setups), 8.0), squeeze=False)
    seeds_of = lambda setup: sorted({r['seed'] for r in rows if r['setup'] == setup})  # noqa: E731
    panels = (('white_excess', 'residual subspace alignment\n(whitened, excess over null)'),
              ('member_minus_anchor', 'member minus anchor alignment\n(linear kernel)'))
    for c, setup in enumerate(setups):
        groups = GROUPS[setup]
        walk = main_walk[setup]
        steps = _steps(rows, setup, walk)
        for p_i, (metric, ylabel) in enumerate(panels):
            ax = axes[p_i, c]
            for k, (g, members) in enumerate(groups.items()):
                m, h = [], []
                for s in steps:
                    per_seed = []
                    for seed in seeds_of(setup):
                        v = [r[metric] for r in _sel(rows, setup=setup, walk=walk, step=s, seed=seed)
                             if r['task'] in members]
                        if v:
                            per_seed.append(np.mean(v))
                    mm, hh, _ = _ci(per_seed)
                    m.append(mm)
                    h.append(hh if np.isfinite(hh) else 0)
                m, h = np.array(m), np.array(h)
                ax.plot(steps, m, color=COLORS[k], lw=2, marker='o', ms=4, label=g)
                ax.fill_between(steps, m - h, m + h, color=COLORS[k], alpha=0.15, lw=0)
                ind = [r[metric] for r in _sel(rows, setup=setup, walk='independent')
                       if r['task'] in members]
                ax.axhline(np.mean(ind), color=COLORS[k], lw=1, ls=':')
            ax.set_xscale('log')
            if p_i == 0:
                ax.set_title(f'{setup}: {walk} walk', fontsize=9, color='#191919')
            else:
                ax.axhline(0, color=GREY, lw=0.8)
            if c == 0:
                ax.set_ylabel(ylabel)
            ax.legend(frameon=False, fontsize=7)
            ax.grid(alpha=0.25, lw=0.5)
        ax = axes[2, c]
        first = 'label' if 'label' in _tasks(runs, setup) else 's2'
        for k, (metric, name) in enumerate((('gain_full', 'gain full'), ('gain_64', 'gain 64'))):
            mm = [_ci([r[metric] for r in _sel(rows, setup=setup, walk=walk, step=s, task=first)])
                  for s in steps]
            m = np.array([x[0] for x in mm])
            h = np.array([x[1] if np.isfinite(x[1]) else 0 for x in mm])
            ax.plot(steps, m, color=COLORS[k], lw=2, marker='o', ms=4, label=name)
            ax.fill_between(steps, m - h, m + h, color=COLORS[k], alpha=0.15, lw=0)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xscale('log')
        ax.set_xlabel('walk step')
        if c == 0:
            ax.set_ylabel('probe gain on "%s" (points)' % first)
        else:
            ax.set_ylabel(f'probe gain on {first} (points)')
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    fig.text(0.01, 0.005, 'Dotted lines: independent anchors as members. Bands: 95 % t-intervals over 3 seeds.',
             fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out / 'alignment_by_step.png', dpi=150)
    plt.close(fig)

    # Scatter: alignment excess vs probe gain, all members, label (or s2) task, per setup.
    fig, axes = plt.subplots(1, len(setups), figsize=(3.2 * len(setups), 3.0), squeeze=False)
    for c, setup in enumerate(setups):
        ax = axes[0, c]
        task = 'label' if 'label' in _tasks(runs, setup) else 's2'
        walks = _walks(rows, setup)
        for k, walk in enumerate(['residual', 'random'] + [w for w in walks if w not in ('residual', 'random')][:1]):
            sub = _sel(rows, setup=setup, walk=walk, task=task)
            ax.scatter([r['excess'] for r in sub], [r['gain_full'] for r in sub], s=18,
                       color=COLORS[k], edgecolor='white', lw=0.5, label=walk)
        sub = _sel(rows, setup=setup, walk='independent', task=task)
        ax.scatter([r['excess'] for r in sub], [r['gain_full'] for r in sub], s=22, marker='s',
                   color=GREY, edgecolor='white', lw=0.5, label='independent')
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_title(f'{setup}: task {task}', fontsize=9)
        ax.set_xlabel('residual alignment excess')
        if c == 0:
            ax.set_ylabel('probe gain, full labels (points)')
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / 'alignment_vs_gain.png', dpi=150)
    plt.close(fig)
