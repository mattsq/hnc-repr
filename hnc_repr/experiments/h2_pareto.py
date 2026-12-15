"""E2 / H2: drift-versus-gain Pareto frontier for steering objectives and baselines.

Usage:
    python -m hnc_repr.experiments.h2_pareto run --out results/e2_h2_pareto --workers 4
    python -m hnc_repr.experiments.h2_pareto analyze --out results/e2_h2_pareto

``run`` writes one JSON per (dataset, seed, method) unit under ``<out>/raw``.
``analyze`` aggregates them into ``summary.json``, ``pareto.png`` and the tables
used in ``REPORT.md``.

Design notes
- The anchor, splits, frozen corruption draws and teacher outputs are rebuilt
  deterministically from the seed in every unit, exactly as ``tabular.main``
  does, so units are independent and results are paired across methods.
- Members are built sequentially up to the largest member count; the bank of
  ``k`` members is the prefix of the first ``k`` endpoints (members 2 and 4
  share their first two endpoints for a given seed and config).
- Probes: fixed C=1.0 (``probes.probe``). The probe pool is the union of the
  original probe-train and probe-test partitions (rows never used for
  pretraining or steering). It is split ``repeats`` times 50/50 stratified;
  "full" trains on the whole train half, "64" on a class-covering 64-row
  subset of it. Accuracy is averaged over the repeats, and the same splits are
  used for every method of a given seed.
- Out-of-sample residual novelty is ``residual_novelty`` on clean rows disjoint
  from the steering rows (pretraining pool plus source hold-out), against the
  previous members' embeddings on the same rows.
"""
import argparse
import itertools
import json
import math
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from ..core import continuation_step
from ..objectives import linear_cka, residual_novelty, logdet_gain
from ..probes import probe
from ..tabular import load_data, split_indices, preprocess, corrupt, pretrain, functional_model
from ..baselines import perturb_restore_step, diversity_distill

OBJECTIVES = ('cka', 'residual', 'logdet', 'random')
HNC_METHODS = OBJECTIVES + ('perturb_restore',)
TOLERANCES = (1e-5, 1e-4, 1e-3, 1e-2)
STEP_SIZES = (0.05, 0.1, 0.2)
DISTILL_DIVERSITY = (0.0, 0.1, 1.0)
DISTILL_STEPS = (300, 1000)
DEFAULTS = dict(members=4, steps=10, pretrain_steps=300, width=64, embedding=16,
                steering_size=256, cg_steps=12, damping=1e-3, corruption=0.3,
                probe_c=1.0, repeats=10, label_budget=64)


def method_configs(method, quick=False, cfg=None):
    if method in HNC_METHODS:
        tolerances = (cfg or {}).get('tolerances', TOLERANCES)
        step_sizes = (cfg or {}).get('step_sizes', STEP_SIZES)
        tols = TOLERANCES[1:3] if quick else tolerances
        steps = STEP_SIZES[1:2] if quick else step_sizes
        return [dict(tolerance=t, step_size=s) for t, s in itertools.product(tols, steps)]
    if method == 'distill':
        steps = DISTILL_STEPS[:1] if quick else DISTILL_STEPS
        return [dict(diversity=d, distill_steps=s) for d, s in itertools.product(DISTILL_DIVERSITY, steps)]
    if method in ('independent', 'duplicate'):
        return [dict()]
    raise ValueError(method)


def probe_splits(y, seed, repeats, budget):
    """Stratified 50/50 splits of the probe pool plus a class-covering label subset."""
    rng = np.random.default_rng(seed + 7919)
    classes = np.unique(y)
    splits = []
    for _ in range(repeats):
        train, test = [], []
        for c in classes:
            idx = rng.permutation(np.flatnonzero(y == c))
            half = len(idx) // 2
            train.append(idx[:half]); test.append(idx[half:])
        train, test = rng.permutation(np.concatenate(train)), np.concatenate(test)
        # Class coverage: one row per class first, then fill at random.
        first = np.array([train[np.flatnonzero(y[train] == c)[0]] for c in classes])
        rest = rng.permutation(np.setdiff1d(train, first))[:max(0, budget - len(first))]
        splits.append((train, test, np.concatenate([first, rest])))
    return splits


class Context:
    """Seed-specific data, anchor and teacher, rebuilt as in tabular.main."""

    def __init__(self, dataset, seed, cfg):
        torch.set_num_threads(1)
        self.cfg, self.seed, self.dataset = cfg, seed, dataset
        raw, y = load_data(dataset, None, None, seed)
        self.parts = parts = split_indices(len(raw), seed)
        x = preprocess(raw, parts[0])
        self.pool, steer, self.hold = x[parts[0]], x[parts[1]], x[parts[2]]
        self.steer = steer[:cfg['steering_size']]
        gen = torch.Generator().manual_seed(seed + 42)
        sc, _ = corrupt(self.steer, self.pool, cfg['corruption'], gen)
        hc, self.hold_mask = corrupt(self.hold, self.pool, cfg['corruption'], gen)
        self.gen_state = gen.get_state()
        self.sx = torch.cat([self.steer, sc]); self.hx = torch.cat([self.hold, hc])
        self.oos = torch.cat([self.pool, self.hold])
        t0 = time.perf_counter()
        self.anchor = pretrain(self.pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'],
                               seed, cfg['corruption'])
        self.pretrain_time = time.perf_counter() - t0
        self.t0, self.run = functional_model(self.anchor)
        with torch.no_grad():
            self.teacher = self.run(self.t0, self.sx)[0]
            self.hold_teacher = self.run(self.t0, self.hx)[0]
        probe_idx = np.concatenate([parts[3], parts[4]])
        self.probe_x, self.probe_y = x[probe_idx], y[probe_idx]
        self.splits = probe_splits(self.probe_y, seed, cfg['repeats'], cfg['label_budget'])
        self.anchor_feats = self.features(self.run, self.t0)

    def generator(self):
        g = torch.Generator(); g.set_state(self.gen_state.clone()); return g

    @torch.no_grad()
    def features(self, run, theta):
        return run(theta, self.probe_x)[1].numpy()

    def probe_scores(self, blocks):
        out = {}
        for name, which in (('full', 0), (f"l{self.cfg['label_budget']}", 2)):
            accs = []
            for split in self.splits:
                tr, te = split[which], split[1]
                accs.append(probe([b[tr] for b in blocks], [b[te] for b in blocks],
                                  self.probe_y[tr], self.probe_y[te], c=self.cfg['probe_c'], seed=self.seed))
            out[name] = float(np.mean(accs))
        return out

    @torch.no_grad()
    def endpoint_metrics(self, run, theta, previous):
        """Source and novelty metrics; ``previous`` is a list of (run, theta) for earlier members."""
        pred = run(theta, self.hx)[0]
        r, m = pred[len(self.hold):].chunk(2, dim=1)
        z_in, z_out = run(theta, self.steer)[1], run(theta, self.oos)[1]
        e_in = torch.cat([pr(pt, self.steer)[1] for pr, pt in previous], dim=1)
        e_out = torch.cat([pr(pt, self.oos)[1] for pr, pt in previous], dim=1)
        e_hold = torch.cat([pr(pt, self.hold)[1] for pr, pt in previous], dim=1)
        a_out = self.run(self.t0, self.oos)[1]
        steer_drift = float((run(theta, self.sx)[0] - self.teacher).square().mean())
        return {
            'heldout_teacher_mse': float((pred - self.hold_teacher).square().mean()),
            'steering_teacher_mse': steer_drift,
            'heldout_reconstruction_mse': float((r - self.hold).square().mean()),
            'heldout_mask_accuracy': float(((m > 0) == self.hold_mask).float().mean()),
            'novelty_in_sample': float(residual_novelty(z_in, e_in)),
            'novelty_out_of_sample': float(residual_novelty(z_out, e_out)),
            'novelty_holdout_only': float(residual_novelty(run(theta, self.hold)[1], e_hold)),
            'cka_to_anchor': float(linear_cka(z_out, a_out)),
            'relative_weight_distance': (float((theta - self.t0).norm() / self.t0.norm())
                                         if theta.shape == self.t0.shape else None),
        }


def build_hnc(ctx, method, tolerance, step_size):
    cfg, run = ctx.cfg, ctx.run
    gen = ctx.generator()
    members, member_logs = [ctx.t0], []
    output = lambda v: run(v, ctx.sx)[0]  # noqa: E731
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
        t, accepted = ctx.t0.clone(), 0
        for s in range(cfg['steps']):
            if method == 'perturb_restore':
                t, info = perturb_restore_step(t, output, ctx.teacher, step_size=step_size,
                                               tolerance=tolerance, generator=gen)
            else:
                use = None if s == 0 or method == 'random' else objective
                t, info = continuation_step(t, output, ctx.teacher, use, damping=cfg['damping'],
                                            step_size=step_size, cg_steps=cfg['cg_steps'],
                                            tolerance=tolerance, generator=gen)
            accepted += info['accepted']
        wall = time.perf_counter() - start
        metrics = ctx.endpoint_metrics(run, t, [(run, p) for p in members])
        member_logs.append(dict(member=i + 1, wall_time=wall, accepted_steps=accepted, **metrics))
        members.append(t)
    return [(run, t) for t in members[1:]], member_logs


def build_distill(ctx, diversity, distill_steps):
    cfg = ctx.cfg
    members, member_logs = [(ctx.run, ctx.t0)], []
    teacher = lambda x: ctx.run(ctx.t0, x)  # noqa: E731
    for i in range(cfg['members']):
        with torch.no_grad():
            existing = [r(t, ctx.steer)[1] for r, t in members]
        student, log = diversity_distill(teacher, ctx.pool, existing, ctx.steer, width=cfg['width'],
                                         embedding=cfg['embedding'], steps=distill_steps,
                                         diversity=diversity, probability=cfg['corruption'],
                                         seed=ctx.seed * 1000 + 500 + i)
        theta, run = functional_model(student)
        metrics = ctx.endpoint_metrics(run, theta, members)
        member_logs.append(dict(member=i + 1, wall_time=log['wall_time'], **metrics))
        members.append((run, theta))
    return members[1:], member_logs


def build_independent(ctx):
    cfg = ctx.cfg
    members, member_logs = [(ctx.run, ctx.t0)], []
    for i in range(cfg['members']):
        start = time.perf_counter()
        model = pretrain(ctx.pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'],
                         ctx.seed + i + 100, cfg['corruption'])
        wall = time.perf_counter() - start
        theta, run = functional_model(model)
        metrics = ctx.endpoint_metrics(run, theta, members)
        member_logs.append(dict(member=i + 1, wall_time=wall, **metrics))
        members.append((run, theta))
    return members[1:], member_logs


def build_duplicate(ctx):
    """Control: the anchor repeated. Isolates probe effects of block concatenation itself."""
    members, member_logs = [(ctx.run, ctx.t0)], []
    for i in range(ctx.cfg['members']):
        metrics = ctx.endpoint_metrics(ctx.run, ctx.t0, members)
        member_logs.append(dict(member=i + 1, wall_time=0.0, **metrics))
        members.append((ctx.run, ctx.t0))
    return members[1:], member_logs


def run_unit(args):
    dataset, seed, method, cfg, out, quick = args
    path = Path(out) / 'raw' / f'{dataset}_s{seed}_{method}.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    ctx = Context(dataset, seed, cfg)
    records = []
    for config in method_configs(method, quick, cfg):
        if method in HNC_METHODS:
            members, logs = build_hnc(ctx, method, **config)
        elif method == 'distill':
            members, logs = build_distill(ctx, **config)
        elif method == 'duplicate':
            members, logs = build_duplicate(ctx)
        else:
            members, logs = build_independent(ctx)
        feats = [ctx.features(r, t) for r, t in members]
        banks = {}
        for k in sorted({2, cfg['members']}):
            if k <= len(feats):
                banks[str(k)] = ctx.probe_scores([ctx.anchor_feats] + feats[:k])
        records.append(dict(config=config, members=logs, banks=banks))
    result = dict(dataset=dataset, seed=seed, method=method, cfg=cfg,
                  split_sizes=[len(p) for p in ctx.parts], steering_rows=len(ctx.steer),
                  oos_rows=len(ctx.oos), probe_pool=len(ctx.probe_y), pretrain_time=ctx.pretrain_time,
                  anchor=ctx.probe_scores([ctx.anchor_feats]), records=records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return str(path)


# ---------------------------------------------------------------- analysis

def ci95(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()), float('nan')
    from scipy.stats import t as student_t  # scipy ships with scikit-learn
    return float(v.mean()), float(student_t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))


def load_units(out):
    units = {}
    for path in sorted((Path(out) / 'raw').glob('*.json')):
        u = json.loads(path.read_text())
        units[(u['dataset'], u['seed'], u['method'])] = u
    return units


def config_key(config):
    return ','.join(f'{k}={v:g}' for k, v in sorted(config.items())) or 'default'


def collect(units):
    """Rows: one per (dataset, method, config, k, seed) with bank-level metrics."""
    rows = []
    for (dataset, seed, method), u in units.items():
        indep = units.get((dataset, seed, 'independent'))
        for rec in u['records']:
            for k, scores in rec['banks'].items():
                ms = rec['members'][:int(k)]
                row = dict(dataset=dataset, seed=seed, method=method, config=config_key(rec['config']),
                           k=int(k), **{f'acc_{b}': v for b, v in scores.items()},
                           **{f'anchor_{b}': v for b, v in u['anchor'].items()})
                if indep is not None:
                    row.update({f'indep_{b}': v for b, v in indep['records'][0]['banks'][k].items()})
                for key in ('heldout_teacher_mse', 'heldout_reconstruction_mse', 'heldout_mask_accuracy',
                            'novelty_in_sample', 'novelty_out_of_sample', 'novelty_holdout_only',
                            'cka_to_anchor', 'relative_weight_distance', 'wall_time', 'accepted_steps',
                            'steering_teacher_mse'):
                    vals = [m.get(key) for m in ms if m.get(key) is not None]
                    row[key] = float(np.mean(vals)) if vals else None
                row['wall_time_total'] = float(sum(m['wall_time'] for m in ms))
                row['max_heldout_teacher_mse'] = float(max(m['heldout_teacher_mse'] for m in ms))
                rows.append(row)
    return rows


def summarise(rows, budgets):
    groups = {}
    for r in rows:
        groups.setdefault((r['dataset'], r['method'], r['config'], r['k']), []).append(r)
    summary = []
    for (dataset, method, config, k), rs in sorted(groups.items()):
        s = dict(dataset=dataset, method=method, config=config, k=k, seeds=len(rs))
        for b in budgets:
            s[f'acc_{b}'] = ci95([r[f'acc_{b}'] for r in rs])
            s[f'gain_vs_anchor_{b}'] = ci95([r[f'acc_{b}'] - r[f'anchor_{b}'] for r in rs])
            if all(f'indep_{b}' in r for r in rs):
                s[f'diff_vs_indep_{b}'] = ci95([r[f'acc_{b}'] - r[f'indep_{b}'] for r in rs])
        for key in ('heldout_teacher_mse', 'max_heldout_teacher_mse', 'heldout_reconstruction_mse',
                    'heldout_mask_accuracy', 'novelty_in_sample', 'novelty_out_of_sample',
                    'novelty_holdout_only', 'cka_to_anchor', 'relative_weight_distance',
                    'wall_time_total', 'accepted_steps', 'steering_teacher_mse'):
            vals = [r[key] for r in rs if r[key] is not None]
            s[key] = ci95(vals) if vals else None
        if all(r['novelty_in_sample'] is not None for r in rs):
            s['novelty_in_minus_out'] = ci95([r['novelty_in_sample'] - r['novelty_out_of_sample'] for r in rs])
        summary.append(s)
    return summary


def paired_method_diffs(rows, a, b, budget):
    """Paired a-minus-b differences at matched (dataset, config, k, seed); seeds averaged over configs first."""
    index = {(r['dataset'], r['method'], r['config'], r['k'], r['seed']): r for r in rows}
    out = {}
    for (dataset, method, config, k, seed), r in index.items():
        if method != a:
            continue
        other = index.get((dataset, b, config, k, seed)) or index.get((dataset, b, 'default', k, seed))
        if other is None:
            continue
        out.setdefault((dataset, k), {}).setdefault(seed, []).append(r[f'acc_{budget}'] - other[f'acc_{budget}'])
    return {key: ci95([np.mean(v) for v in per_seed.values()]) for key, per_seed in out.items()}


def per_config_diffs(rows, a, b, budget):
    """Paired a-minus-b differences for each config separately (b may be a single-config method)."""
    index = {(r['dataset'], r['method'], r['config'], r['k'], r['seed']): r for r in rows}
    out = {}
    for (dataset, method, config, k, seed), r in index.items():
        if method != a:
            continue
        other = index.get((dataset, b, config, k, seed)) or index.get((dataset, b, 'default', k, seed))
        if other is not None:
            out.setdefault((dataset, k, config), []).append(r[f'acc_{budget}'] - other[f'acc_{budget}'])
    return {key: ci95(v) for key, v in out.items()}


def budget_table(summary, budgets, drift_budgets=(1e-4, 1e-3, 1e-2, 1e-1)):
    """Best mean gain per method among configs whose mean held-out teacher MSE is within each budget.

    Descriptive only: the config is picked using the same seeds that report it.
    """
    out = []
    for s_key in sorted({(s['dataset'], s['k'], s['method']) for s in summary}):
        dataset, k, method = s_key
        cand = [s for s in summary if (s['dataset'], s['k'], s['method']) == s_key]
        for b in budgets:
            row = dict(dataset=dataset, k=k, method=method, labels=b)
            for d in drift_budgets:
                ok = [s for s in cand if s['heldout_teacher_mse'][0] <= d]
                best = max(ok, key=lambda s: s[f'gain_vs_anchor_{b}'][0]) if ok else None
                row[f'{d:g}'] = (best[f'gain_vs_anchor_{b}'], best['config']) if best else None
            out.append(row)
    return out


def pareto_front(points):
    """Points (drift, gain); return the non-dominated subset sorted by drift."""
    pts = sorted(points)
    front, best = [], -np.inf
    for d, g in pts:
        if g > best:
            front.append((d, g)); best = g
    return front


def plot(summary, out, budgets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = {'cka': '#1f77b4', 'residual': '#d62728', 'logdet': '#2ca02c', 'random': '#7f7f7f',
               'perturb_restore': '#9467bd', 'distill': '#ff7f0e', 'independent': '#000000',
               'duplicate': '#8c564b'}
    datasets = sorted({s['dataset'] for s in summary})
    ks = sorted({s['k'] for s in summary})
    for b in budgets:
        fig, axes = plt.subplots(len(datasets), len(ks), figsize=(5.5*len(ks), 4.2*len(datasets)), squeeze=False)
        for i, dataset in enumerate(datasets):
            for j, k in enumerate(ks):
                ax = axes[i][j]
                for method, colour in colours.items():
                    if method == 'duplicate':
                        dup = [s[f'gain_vs_anchor_{b}'][0]*100 for s in summary
                               if s['dataset'] == dataset and s['k'] == k and s['method'] == method]
                        if dup:
                            ax.axhline(dup[0], c=colour, lw=1.2, ls='--', label='duplicate anchor (control)')
                        continue
                    pts = [(s['heldout_teacher_mse'][0], s[f'gain_vs_anchor_{b}'][0]*100) for s in summary
                           if s['dataset'] == dataset and s['k'] == k and s['method'] == method]
                    if not pts:
                        continue
                    single = method in ('independent', 'duplicate')
                    marker = {'independent': '*', 'duplicate': 's'}.get(method, 'o')
                    ax.scatter(*zip(*pts), s=60 if single else 18, c=colour,
                               alpha=0.5, marker=marker, label=method)
                    front = pareto_front(pts)
                    if len(front) > 1:
                        ax.plot(*zip(*front), c=colour, lw=1.4)
                ax.axhline(0, c='k', lw=0.6, ls=':')
                ax.set_xscale('log')
                ax.set_title(f'{dataset}, members={k}, labels={b}')
                ax.set_xlabel('held-out teacher MSE (mean over members)')
                ax.set_ylabel('probe accuracy gain over anchor (points)')
        axes[0][0].legend(fontsize=7, loc='best')
        fig.tight_layout()
        fig.savefig(Path(out) / f'pareto_{b}.png', dpi=110)
        plt.close(fig)


def plot_combined(sweeps, path, budget='full', k=4):
    """Overlay Pareto fronts of several sweeps (dict label -> summary dir) for each dataset."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = {'cka': '#1f77b4', 'residual': '#d62728', 'logdet': '#2ca02c', 'random': '#7f7f7f',
               'perturb_restore': '#9467bd', 'distill': '#ff7f0e'}
    styles = ['-', '--', ':']
    summaries = {label: json.loads((Path(d) / 'summary.json').read_text())['summary'] for label, d in sweeps.items()}
    datasets = sorted({s['dataset'] for v in summaries.values() for s in v})
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5*len(datasets) + 2.5, 4.8), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        for (label, summary), ls in zip(summaries.items(), styles):
            for method, colour in colours.items():
                pts = [(s['heldout_teacher_mse'][0], s[f'gain_vs_anchor_{budget}'][0]*100) for s in summary
                       if s['dataset'] == dataset and s['k'] == k and s['method'] == method]
                front = pareto_front(pts)
                if front:
                    ax.plot(*zip(*front), c=colour, ls=ls, marker='o', ms=3, lw=1.3,
                            label=f'{method} ({label})')
            for s in summary:
                if s['dataset'] == dataset and s['k'] == k and s['method'] == 'independent' and ls == '-':
                    ax.scatter([s['heldout_teacher_mse'][0]], [s[f'gain_vs_anchor_{budget}'][0]*100],
                               marker='*', s=120, c='k', label='independent ensemble', zorder=5)
                if s['dataset'] == dataset and s['k'] == k and s['method'] == 'duplicate' and ls == '-':
                    ax.axhline(s[f'gain_vs_anchor_{budget}'][0]*100, c='#8c564b', ls='--', lw=1,
                               label='duplicate anchor (control)')
        ax.set_xscale('log'); ax.axhline(0, c='k', lw=.5, ls=':')
        ax.set_title(f'{dataset}, members={k}, labels={budget}: Pareto fronts')
        ax.set_xlabel('held-out teacher MSE (mean over members)')
        ax.set_ylabel('probe accuracy gain over anchor (points)')
    axes[0][-1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def analyze(out):
    units = load_units(out)
    rows = collect(units)
    budgets = sorted({k[4:] for r in rows for k in r if k.startswith('acc_')})
    summary = summarise(rows, budgets)
    comparisons = {}
    for a, b in [('residual', 'cka'), ('logdet', 'cka'), ('residual', 'random'), ('logdet', 'random'),
                 ('cka', 'random'), ('random', 'perturb_restore'), ('residual', 'logdet'),
                 ('random', 'duplicate'), ('residual', 'duplicate'), ('independent', 'duplicate')]:
        for budget in budgets:
            for (dataset, k), v in paired_method_diffs(rows, a, b, budget).items():
                comparisons[f'{a}-{b}|{dataset}|k={k}|{budget}'] = v
    config_comparisons = {}
    for a, b in [('residual', 'cka'), ('logdet', 'cka'), ('residual', 'random'), ('logdet', 'random'),
                 ('residual', 'independent'), ('logdet', 'independent'), ('residual', 'duplicate'),
                 ('distill', 'independent'), ('distill', 'duplicate')]:
        for budget in budgets:
            for (dataset, k, config), v in per_config_diffs(rows, a, b, budget).items():
                config_comparisons[f'{a}-{b}|{dataset}|k={k}|{budget}|{config}'] = v
    budget_rows = budget_table(summary, budgets)
    (Path(out) / 'summary.json').write_text(json.dumps(dict(
        summary=summary, comparisons=comparisons, config_comparisons=config_comparisons,
        drift_budget_best=budget_rows), indent=1))
    plot(summary, out, budgets)
    markdown_tables(out)
    return summary, comparisons


def fmt(ci, scale=100, digits=1):
    mean, half = ci
    return f'{mean*scale:+.{digits}f} ± {half*scale:.{digits}f}'


def markdown_tables(out):
    """Markdown tables for REPORT.md, written to <out>/tables.md."""
    data = json.loads((Path(out) / 'summary.json').read_text())
    summary, comparisons = data['summary'], data['comparisons']
    budgets = sorted({k[4:] for s in summary for k in s if k.startswith('acc_')})
    lines = []
    for dataset in sorted({s['dataset'] for s in summary}):
        for k in sorted({s['k'] for s in summary}):
            lines += [f'### {dataset}, members={k}', '',
                      '| method | config | held-out teacher MSE | ' + ' | '.join(
                          f'gain vs anchor ({b}) | vs independent ({b})' for b in budgets)
                      + ' | novelty in / out | CKA to anchor | wall s |',
                      '|' + '---|' * (6 + 2*len(budgets) - 2)]
            for s in summary:
                if s['dataset'] != dataset or s['k'] != k:
                    continue
                cells = [s['method'], s['config'], f"{s['heldout_teacher_mse'][0]:.2e}"]
                for b in budgets:
                    cells.append(fmt(s[f'gain_vs_anchor_{b}']))
                    cells.append(fmt(s[f'diff_vs_indep_{b}']) if f'diff_vs_indep_{b}' in s else 'n/a')
                cells.append(f"{s['novelty_in_sample'][0]:.3f} / {s['novelty_out_of_sample'][0]:.3f}")
                cells.append(f"{s['cka_to_anchor'][0]:.3f}")
                cells.append(f"{s['wall_time_total'][0]:.1f}")
                lines.append('| ' + ' | '.join(cells) + ' |')
            lines.append('')
    lines += ['### Paired method differences (accuracy points, config-averaged per seed, 95% CI over seeds)', '',
              '| comparison | dataset | members | labels | difference |', '|---|---|---|---|---|']
    for key, v in sorted(comparisons.items()):
        pair, dataset, k, b = key.split('|')
        lines.append(f'| {pair} | {dataset} | {k[2:]} | {b} | {fmt(v, digits=2)} |')
    lines += ['', '### Best mean gain over anchor within a held-out drift budget (descriptive, config chosen on the same seeds)', '',
              '| dataset | members | labels | method | ' + ' | '.join(f'MSE <= {d}' for d in ('1e-4', '0.001', '0.01', '0.1')) + ' |',
              '|---|---|---|---|---|---|---|---|']
    for r in data.get('drift_budget_best', []):
        cells = [r['dataset'], str(r['k']), r['labels'], r['method']]
        for d in ('0.0001', '0.001', '0.01', '0.1'):
            v = r.get(d)
            cells.append(fmt(v[0]) if v else '-')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '### Paired differences per config (accuracy points, 95% CI over seeds)', '',
              '| comparison | dataset | members | labels | config | difference |', '|---|---|---|---|---|---|']
    for key, v in sorted(data.get('config_comparisons', {}).items()):
        pair, dataset, k, b, config = key.split('|')
        lines.append(f'| {pair} | {dataset} | {k[2:]} | {b} | {config} | {fmt(v, digits=2)} |')
    (Path(out) / 'tables.md').write_text('\n'.join(lines) + '\n')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'analyze', 'combine'])
    p.add_argument('--out', default='results/e2_h2_pareto')
    p.add_argument('--datasets', nargs='+', default=['synthetic', 'breast-cancer'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--methods', nargs='+', default=list(HNC_METHODS) + ['distill', 'independent', 'duplicate'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--quick', action='store_true', help='Small grid for smoke tests')
    p.add_argument('--tolerances', nargs='+', type=float, default=list(TOLERANCES))
    p.add_argument('--step-sizes', nargs='+', type=float, default=list(STEP_SIZES))
    for key, value in DEFAULTS.items():
        p.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    args = p.parse_args()
    if args.command == 'analyze':
        analyze(args.out)
        return
    if args.command == 'combine':
        sweeps = {'10 steps': args.out, '40 steps': f'{args.out}/steps40', '10 steps, CG 50': f'{args.out}/cg50'}
        sweeps = {k: v for k, v in sweeps.items() if (Path(v) / 'summary.json').exists()}
        for budget in ('full', f'l{args.label_budget}'):
            plot_combined(sweeps, Path(args.out) / f'pareto_combined_{budget}.png', budget=budget)
        return
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    cfg['tolerances'], cfg['step_sizes'] = args.tolerances, args.step_sizes
    jobs = [(d, s, m, cfg, args.out, args.quick) for d in args.datasets for s in args.seeds for m in args.methods]
    # Longest units first so the pool stays busy.
    jobs.sort(key=lambda j: (j[2] in ('independent', 'distill'), j[0] != 'synthetic'))
    with Pool(args.workers) as pool:
        for path in pool.imap_unordered(run_unit, jobs):
            print('done', path, flush=True)
    analyze(args.out)


if __name__ == '__main__':
    main()
