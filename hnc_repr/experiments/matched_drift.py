"""G1: is the steering gain real? Random, noise and unprojected controls at matched drift.

Usage:
    python -m hnc_repr.experiments.matched_drift run --workers 4
    python -m hnc_repr.experiments.matched_drift analyze

Question. Under the protocol v2 tuned probe, steered banks (residual, logdet)
gain several points over the anchor at full labels on synthetic, but a bank of
random null-space walks also gains about +4 (F2). Is the steered gain
information the walk adds, or the tuned probe reading tiny differences between
near-identical blocks?

Units are one (dataset, seed). Two anchor families:

* ``synthetic`` and ``breast-cancer`` use the round 1 / F2 anchor (width 64,
  embedding 16, 300 steps; ``h2_pareto.Context``), where F2 found the random
  bank's +4 points.
* Three strong-anchor tables from F3 stage 2 where HNC beat the anchor and the
  duplicated anchor (``adult``, ``california-housing``, ``digits``), with F3's
  selected recipe (``pretraining.pretrain_strong``, width 256, MLP heads).

Methods, each built as a 4-member bank whose 2-member bank is its prefix:

* ``residual``, ``logdet``, ``cka``: null-space steering (``cka`` on the small
  anchor only, to fit the time budget);
* ``random``: soft-null-space random walk (``controls.random_bank``), same
  step settings;
* ``unprojected``: plain residual-gradient steps with the same restoration,
  tolerance and backtracking but no projection. It calls
  ``core.continuation_step`` with ``damping=1e12``, which makes the damped
  operator the identity to 1e-12 so CG returns the raw gradient in one
  iteration;
* ``noisy``: anchor copies with isotropic embedding noise
  (``controls.noisy_copies``) at relative embedding differences ``NOISE_SCALES``;
* the shared control set: anchor, raw, raw + anchor, duplicated anchor,
  independent ensemble and single wider anchor at 2 and 4 members.

Drift-indexed fronts. Each continuation method runs 40 steps per member at
every (step size, tolerance) setting and is snapshotted after 10, 20 and 40
steps. To fit the budget, members are steered against the previous members'
40-step endpoints, and the 10- and 20-step banks are the snapshots of those
same walks (exact for ``random``; for steered methods the objective of member
``i`` at an early snapshot referred to the later endpoints of members before
it). Small-anchor grid: step {0.05, 0.1, 0.2} x tolerance {1e-2, 1e-3}.
Strong-anchor grid: step {0.1, 0.2} x tolerance 1e-3 (F3's tolerance).

Solver: ``cg_steps=50``, damping 1e-3, ``diagnostics=True``; the CG relative
residual of every step is logged and members whose mean is above 0.3 are
flagged.

Probes: protocol v2. Classification uses ``evaluation.tuned_probe``
(total-variance scaling, nested C over 1e-2..1e5); regression uses
``strong_anchor.tuned_ridge(..., clip=True)``. E2-style pool: probe-train plus
probe-test, 10 stratified 50/50 resplits per seed, "full" and a
class-covering 64-label subset. The chosen C (or ridge alpha) is stored as the
mean log10 over resplits.

Per member and snapshot: held-out teacher MSE (drift), relative embedding
difference ``||Z_member - Z_anchor|| / ||Z_anchor||`` on the probe pool, and
residual novelty in-sample (steering rows) and out-of-sample (disjoint clean
rows) via ``novelty.novelty_report``.
"""
import argparse
import json
import math
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..controls import (control_set, encoder, noisy_copies, pretrain_independent,
                        pretrain_wide, random_bank)
from ..core import continuation_step
from ..evaluation import tuned_probe
from ..novelty import novelty_report, relative_difference
from ..objectives import linear_cka, logdet_gain, residual_novelty
from ..pretraining import PretrainConfig, pretrain_strong
from ..tabular import corrupt, functional_model
from .h2_pareto import DEFAULTS as H2_DEFAULTS, Context
from .h2_pareto import probe_splits as stratified_splits
from .strong_anchor import load_task, regression_splits, size_class, tuned_ridge

OUT = Path('results/g1_matched_drift')
SMALL = ('synthetic', 'breast-cancer')
STRONG = ('adult', 'california-housing', 'digits')
MEMBERS = 4
BANK_SIZES = (2, 4)
SNAPSHOTS = (10, 20, 40)
NOISE_SCALES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
UNPROJECTED_DAMPING = 1e12
GRIDS = {
    'small': dict(methods=('residual', 'logdet', 'cka', 'random', 'unprojected'),
                  step_sizes=(0.05, 0.1, 0.2), tolerances=(1e-2, 1e-3)),
    'strong': dict(methods=('residual', 'logdet', 'random', 'unprojected'),
                   step_sizes=(0.1, 0.2), tolerances=(1e-3,)),
}
SOLVER = dict(cg_steps=50, damping=1e-3, corruption=0.3, steering_size=256)
CG_FLAG = 0.3
REPEATS, BUDGET = 10, 64
SELECTION = Path('results/f3_strong_anchor/stage1/selection.json')
STEERED = ('residual', 'logdet', 'cka')


def family(dataset):
    return 'small' if dataset in SMALL else 'strong'


# ------------------------------------------------------------------ setup

class Setup:
    """Data, anchor, teacher, probe pool and controls for one (dataset, seed).

    Attributes used downstream: ``run``, ``t0``, ``steer``, ``sx``, ``hx``,
    ``oos``, ``teacher``, ``hold_teacher``, ``gen_state``, ``probe_x``,
    ``probe_y``, ``splits``, ``classification``, ``controls`` (name -> blocks)
    and ``times``.
    """

    def __init__(self, dataset, seed, recipes=None):
        self.dataset, self.seed, self.family = dataset, seed, family(dataset)
        self.times = {}
        if self.family == 'small':
            self._small()
        else:
            self._strong(recipes)
        with torch.no_grad():
            self.anchor_feats = self.features(self.t0)

    def _small(self):
        cfg = dict(H2_DEFAULTS, members=MEMBERS, repeats=REPEATS, label_budget=BUDGET)
        ctx = Context(self.dataset, self.seed, cfg)
        self.run, self.t0 = ctx.run, ctx.t0
        self.steer, self.sx, self.hx, self.oos = ctx.steer, ctx.sx, ctx.hx, ctx.oos
        self.teacher, self.hold_teacher, self.gen_state = ctx.teacher, ctx.hold_teacher, ctx.gen_state
        self.probe_x, self.probe_y = ctx.probe_x, np.asarray(ctx.probe_y)
        self.splits, self.classification = ctx.splits, True
        self.times['anchor'] = ctx.pretrain_time
        kw = dict(width=cfg['width'], embedding=cfg['embedding'], steps=cfg['pretrain_steps'],
                  corruption=cfg['corruption'], seed=self.seed)
        ind, self.times['independent'] = pretrain_independent(ctx.pool, MEMBERS, **kw)
        wide, self.times['wide'] = {}, {}
        for m in BANK_SIZES:
            model, self.times['wide'][m] = pretrain_wide(ctx.pool, m, **kw)
            wide[m] = encoder(model)(self.probe_x)
        self.controls = control_set(ctx.anchor_feats, raw=self.probe_x.numpy(),
                                    independent=[encoder(m)(self.probe_x) for m in ind],
                                    wide=wide, member_counts=BANK_SIZES)

    def _strong(self, recipes):
        task = load_task(self.dataset, self.seed)
        recipe = PretrainConfig(**recipes[size_class(task['rows'])]['config'])
        parts, x = task['parts'], task['x']
        pool, steer, hold = x[parts[0]], x[parts[1]][:SOLVER['steering_size']], x[parts[2]]
        gen = torch.Generator().manual_seed(self.seed + 42)
        sc, _ = corrupt(steer, pool, SOLVER['corruption'], gen)
        hc, _ = corrupt(hold, pool, SOLVER['corruption'], gen)
        self.steer, self.sx, self.hx = steer, torch.cat([steer, sc]), torch.cat([hold, hc])
        self.oos = torch.cat([pool, hold])
        self.gen_state = gen.get_state()
        idx = np.concatenate([parts[3], parts[4]])
        self.probe_x, self.probe_y = x[idx], np.asarray(task['y'])[idx]
        self.classification = task['task'] == 'classification'
        self.splits = (stratified_splits(self.probe_y, self.seed, REPEATS, BUDGET) if self.classification
                       else regression_splits(len(self.probe_y), self.seed, REPEATS, BUDGET))

        def pre(seed_, **kw):
            start = time.perf_counter()
            model, _ = pretrain_strong(pool, recipe, seed=seed_, **kw)
            return model, time.perf_counter() - start
        anchor, self.times['anchor'] = pre(self.seed)
        self.t0, self.run = functional_model(anchor)
        with torch.no_grad():
            self.teacher, self.hold_teacher = self.run(self.t0, self.sx)[0], self.run(self.t0, self.hx)[0]
        ind, self.times['independent'] = [], []
        for i in range(MEMBERS):          # F3 stage 2 convention: seeds seed + 100 + i
            model, wall = pre(self.seed + 100 + i)
            ind.append(encoder(model)(self.probe_x))
            self.times['independent'].append(wall)
        wide, self.times['wide'] = {}, {}
        for m in BANK_SIZES:              # F3: embedding * (m + 1), same width
            model, self.times['wide'][m] = pre(self.seed, embedding=recipe.embedding * (m + 1))
            wide[m] = encoder(model)(self.probe_x)
        a = encoder(anchor)(self.probe_x)
        self.controls = control_set(a, raw=self.probe_x.numpy(), independent=ind, wide=wide,
                                    member_counts=BANK_SIZES)

    def generator(self):
        g = torch.Generator()
        g.set_state(self.gen_state.clone())
        return g

    @torch.no_grad()
    def features(self, theta):
        return self.run(theta, self.probe_x)[1].numpy()

    @torch.no_grad()
    def drift(self, theta):
        """Held-out teacher MSE (corrupted and clean source hold-out rows)."""
        return float((self.run(theta, self.hx)[0] - self.hold_teacher).square().mean())

    def score(self, blocks):
        """Mean probe score and mean log10 C (or ridge alpha) per label budget."""
        out = {}
        for name, which in (('full', 0), (f'l{BUDGET}', 2)):
            vals, reg = [], []
            for split in self.splits:
                tr, te = split[which], split[1]
                a, b = [blk[tr] for blk in blocks], [blk[te] for blk in blocks]
                if self.classification:
                    r = tuned_probe(a, b, self.probe_y[tr], self.probe_y[te], seed=self.seed)
                    vals.append(r['accuracy'])
                    reg.append(math.log10(r['c']))
                else:
                    r = tuned_ridge(a, b, self.probe_y[tr], self.probe_y[te], clip=True)
                    vals.append(r['r2'])
                    reg.append(math.log10(r['alpha']))
            out[name] = float(np.mean(vals))
            out[f'log10_reg_{name}'] = float(np.mean(reg))
        return out


# ------------------------------------------------------------------ banks

def build_walks(setup, method, step_size, tolerance, steps=SNAPSHOTS[-1]):
    """Four members for one method and setting; returns snapshots and per-member step logs."""
    run, t0 = setup.run, setup.t0
    gen = setup.generator()
    output = lambda v: run(v, setup.sx)[0]  # noqa: E731
    common = dict(step_size=step_size, tolerance=tolerance, cg_steps=SOLVER['cg_steps'])
    if method == 'random':
        res = random_bank(t0, output, setup.teacher, MEMBERS, steps=steps, snapshots=SNAPSHOTS,
                          damping=SOLVER['damping'], generator=gen, **common)
        return res['snapshots'], res['logs']
    damping = UNPROJECTED_DAMPING if method == 'unprojected' else SOLVER['damping']
    finals, snaps, logs = [t0], {k: [] for k in SNAPSHOTS}, []
    for _ in range(MEMBERS):
        with torch.no_grad():
            blocks = [run(t, setup.steer)[1] for t in finals]
        existing = torch.cat(blocks, dim=1)

        def objective(t, blocks=blocks, existing=existing):
            z = run(t, setup.steer)[1]
            if method == 'cka':
                return -torch.stack([linear_cka(z, b) for b in blocks]).mean()
            if method == 'logdet':
                return logdet_gain(z, existing)
            return residual_novelty(z, existing)      # residual and unprojected
        t, log = t0.clone(), []
        for s in range(1, steps + 1):
            # First step along a random direction, as in E2/F2/F3 (the objective's
            # gradient vanishes at the anchor for a duplicated block).
            t, info = continuation_step(t, output, setup.teacher, None if s == 1 else objective,
                                        damping=damping, generator=gen, diagnostics=True, **common)
            log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                                                 'cg_relative_residual', 'cg_iterations')})
            if s in snaps:
                snaps[s].append(t)
        finals.append(t)
        logs.append(log)
    return snaps, logs


def member_metrics(setup, thetas, logs, steps):
    """Per-member drift, embedding difference, novelty and CG summary for one snapshot."""
    run, t0 = setup.run, setup.t0
    embed = lambda t: (lambda x: run(t, x)[1])  # noqa: E731
    out, previous = [], [t0]
    for i, t in enumerate(thetas):
        cg = [s['cg_relative_residual'] for s in logs[i][:steps] if s['cg_relative_residual'] is not None]
        nov = novelty_report(embed(t), [embed(p) for p in previous], setup.steer, setup.oos)
        out.append(dict(member=i + 1, heldout_teacher_mse=setup.drift(t),
                        relative_embedding_difference=relative_difference(setup.features(t), setup.anchor_feats),
                        relative_weight_distance=float((t - t0).norm() / t0.norm()),
                        accepted_steps=int(sum(bool(s['accepted']) for s in logs[i][:steps])),
                        cg_relative_residual_mean=float(np.mean(cg)) if cg else float('nan'),
                        cg_flag=bool(cg and np.mean(cg) > CG_FLAG), **nov))
        previous.append(t)
    return out


def bank_record(setup, blocks, members, **meta):
    rec = dict(meta, scores=setup.score(blocks))
    if members:
        rec['drift'] = float(np.mean([m['heldout_teacher_mse'] for m in members]))
        rec['embedding_difference'] = float(np.mean([m['relative_embedding_difference'] for m in members]))
        rec['novelty_out_of_sample'] = float(np.mean([m['novelty_out_of_sample'] for m in members]))
        rec['novelty_in_sample'] = float(np.mean([m['novelty_in_sample'] for m in members]))
        rec['cg_relative_residual_mean'] = float(np.nanmean([m['cg_relative_residual_mean'] for m in members]))
        rec['cg_flagged_members'] = int(sum(m['cg_flag'] for m in members))
    return rec


def run_unit(args):
    dataset, seed, out = args
    path = Path(out) / 'raw' / f'{dataset}_s{seed}.json'
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    start = time.perf_counter()
    recipes = json.loads(SELECTION.read_text()) if family(dataset) == 'strong' else None
    setup = Setup(dataset, seed, recipes)
    grid = GRIDS[setup.family]
    controls = {name: setup.score(blocks) for name, blocks in setup.controls.items()}
    banks, members_log, walk_time = [], {}, {}
    a = setup.anchor_feats
    for method in grid['methods']:
        for step_size in grid['step_sizes']:
            for tol in grid['tolerances']:
                t = time.perf_counter()
                snaps, logs = build_walks(setup, method, step_size, tol)
                key = f'{method}|{step_size}|{tol}'
                walk_time[key] = time.perf_counter() - t
                for steps in SNAPSHOTS:
                    mets = member_metrics(setup, snaps[steps], logs, steps)
                    members_log[f'{key}|{steps}'] = mets
                    feats = [setup.features(th) for th in snaps[steps]]
                    for m in BANK_SIZES:
                        banks.append(bank_record(setup, [a] + feats[:m], mets[:m], method=method,
                                                 step_size=step_size, tolerance=tol, steps=steps, m=m))
    for scale in NOISE_SCALES:
        copies = noisy_copies(a, scale, MEMBERS, seed=setup.seed * 1000 + int(round(scale * 1e4)))
        diffs = [relative_difference(c, a) for c in copies]
        for m in BANK_SIZES:
            rec = dict(method='noisy', scale=scale, m=m, scores=setup.score([a] + copies[:m]),
                       embedding_difference=float(np.mean(diffs[:m])))
            banks.append(rec)
    result = dict(dataset=dataset, seed=seed, family=setup.family, grid=grid, solver=SOLVER,
                  snapshots=SNAPSHOTS, noise_scales=NOISE_SCALES, probe_pool=int(len(setup.probe_y)),
                  classification=setup.classification, parameters=int(setup.t0.numel()),
                  controls=controls, banks=banks, members=members_log,
                  times=dict(setup.times, walks=walk_time, unit=time.perf_counter() - start))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'{dataset} s{seed} done in {time.perf_counter() - start:.0f}s', flush=True)
    return str(path)


# ------------------------------------------------------------------ analysis

def ci95(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float('nan'), float('nan')
    if len(v) < 2:
        return float(v.mean()), float('nan')
    from scipy.stats import t as student_t
    return float(v.mean()), float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def front_value(points, level):
    """Gain at ``level`` by linear interpolation in log10(x) along a front of (x, gain) points.

    Points sharing an x are averaged. Returns NaN outside the front's x range
    (no extrapolation).
    """
    pts = [(math.log10(x), g) for x, g in points if x > 0 and np.isfinite(g)]
    if not pts:
        return float('nan')
    xs = np.array(sorted({p[0] for p in pts}))
    ys = np.array([np.mean([g for x, g in pts if x == u]) for u in xs])
    lv = math.log10(level)
    if lv < xs[0] - 1e-12 or lv > xs[-1] + 1e-12:
        return float('nan')
    return float(np.interp(lv, xs, ys))


def matched_levels(per_seed_ranges, count=3):
    """``count`` log-spaced levels inside the range every (method, seed) front covers.

    ``per_seed_ranges`` is a list of (min, max). If the common range is empty,
    levels span the range covered by at least half of the fronts (their medians
    of min and max), and fronts that do not cover a level contribute NaN.
    """
    lo = max(r[0] for r in per_seed_ranges)
    hi = min(r[1] for r in per_seed_ranges)
    common = lo < hi
    if not common:
        lo = float(np.median([r[0] for r in per_seed_ranges]))
        hi = float(np.median([r[1] for r in per_seed_ranges]))
    # Stay strictly inside so interpolation never clamps at an endpoint.
    span = math.log10(hi) - math.log10(lo)
    qs = np.linspace(0.15, 0.85, count) if count > 1 else np.array([0.5])
    return [float(10 ** (math.log10(lo) + q * span)) for q in qs], common


def load_units(out=OUT):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / 'raw').glob('*.json'))]


def _gain(bank, unit, budget):
    return bank['scores'][budget] - unit['controls']['anchor'][budget]


def fronts(unit, method, m, budget, axis):
    """(x, gain over anchor) points for one method; ``axis`` is 'drift' or 'embedding_difference'."""
    return [(b[axis], _gain(b, unit, budget)) for b in unit['banks']
            if b['method'] == method and b['m'] == m and axis in b]


def analyze(out=OUT):
    units = load_units(out)
    datasets = [d for d in SMALL + STRONG if any(u['dataset'] == d for u in units)]
    summary = dict(seeds=sorted({u['seed'] for u in units}), datasets=datasets, cells=[], members={},
                   controls={}, regularisation={})
    budgets = ('full', f'l{BUDGET}')
    for d in datasets:
        us = [u for u in units if u['dataset'] == d]
        methods = list(us[0]['grid']['methods'])
        for m in BANK_SIZES:
            for budget in budgets:
                cell = dict(dataset=d, m=m, labels=budget, n_seeds=len(us))
                # (a) drift axis: continuation methods only.
                ranges = [(min(x for x, _ in f), max(x for x, _ in f))
                          for u in us for meth in methods for f in [fronts(u, meth, m, budget, 'drift')] if f]
                levels, common = matched_levels(ranges)
                cell['drift_levels'], cell['drift_levels_common'] = levels, common
                gains = {meth: [[front_value(fronts(u, meth, m, budget, 'drift'), lv) for u in us]
                                for lv in levels] for meth in methods}
                cell['gain_at_drift'] = {meth: [ci95(g) for g in gains[meth]] for meth in methods}
                cell['diff_at_drift'] = {}
                for s in [x for x in STEERED if x in methods]:
                    for ref in ('random', 'unprojected'):
                        cell['diff_at_drift'][f'{s}-{ref}'] = [
                            ci95(np.subtract(gains[s][i], gains[ref][i])) for i in range(len(levels))]
                cell['diff_at_drift']['unprojected-random'] = [
                    ci95(np.subtract(gains['unprojected'][i], gains['random'][i])) for i in range(len(levels))]
                # (b) embedding-difference axis: all bank methods including noisy copies.
                emethods = methods + ['noisy']
                ranges = [(min(x for x, _ in f), max(x for x, _ in f))
                          for u in us for meth in methods
                          for f in [fronts(u, meth, m, budget, 'embedding_difference')] if f]
                elevels, ecommon = matched_levels(ranges)
                cell['embedding_levels'], cell['embedding_levels_common'] = elevels, ecommon
                eg = {meth: [[front_value(fronts(u, meth, m, budget, 'embedding_difference'), lv) for u in us]
                             for lv in elevels] for meth in emethods}
                cell['gain_at_embedding'] = {meth: [ci95(g) for g in eg[meth]] for meth in emethods}
                cell['diff_at_embedding'] = {}
                for s in [x for x in STEERED if x in methods] + ['random', 'unprojected']:
                    cell['diff_at_embedding'][f'{s}-noisy'] = [
                        ci95(np.subtract(eg[s][i], eg['noisy'][i])) for i in range(len(elevels))]
                for s in [x for x in STEERED if x in methods]:
                    cell['diff_at_embedding'][f'{s}-random'] = [
                        ci95(np.subtract(eg[s][i], eg['random'][i])) for i in range(len(elevels))]
                # Share of the random bank's gain reproduced by noisy copies (ratio of seed means).
                cell['noisy_share_of_random'] = [
                    float(np.nanmean(eg['noisy'][i]) / np.nanmean(eg['random'][i]))
                    if abs(np.nanmean(eg['random'][i])) > 1e-9 else float('nan') for i in range(len(elevels))]
                # Best gain per method over its whole grid (not matched): context only.
                cell['best_gain'] = {meth: ci95([max(g for _, g in fronts(u, meth, m, budget, 'embedding_difference'))
                                                for u in us]) for meth in emethods}
                # Controls versus the anchor and versus the steered banks' best matched point.
                cell['controls_vs_anchor'] = {
                    k: ci95([u['controls'][k][budget] - u['controls']['anchor'][budget] for u in us])
                    for k in us[0]['controls'] if k != 'anchor'}
                summary['cells'].append(cell)
        # Chosen C / alpha (mean log10) per method, full labels, m = 4, at the default-like setting.
        reg = {}
        for meth in methods + ['noisy']:
            for budget in budgets:
                vals = [np.mean([b['scores'][f'log10_reg_{budget}'] for b in u['banks']
                                 if b['method'] == meth and b['m'] == 4]) for u in us]
                reg[f'{meth}/{budget}'] = ci95(vals)
        for k in ('anchor', 'duplicate/m4', 'independent/m4', 'wide/m4', 'raw'):
            for budget in budgets:
                reg[f'{k}/{budget}'] = ci95([u['controls'][k][f'log10_reg_{budget}'] for u in us])
        summary['regularisation'][d] = reg
        # Member diagnostics per method (40-step endpoints, every setting).
        mem = {}
        for meth in methods:
            rows = [x for u in us for key, v in u['members'].items()
                    if key.startswith(meth + '|') and key.endswith('|40') for x in v]
            mem[meth] = dict(
                heldout_teacher_mse=ci95([r['heldout_teacher_mse'] for r in rows]),
                embedding_difference=ci95([r['relative_embedding_difference'] for r in rows]),
                novelty_in_sample=ci95([r['novelty_in_sample'] for r in rows]),
                novelty_out_of_sample=ci95([r['novelty_out_of_sample'] for r in rows]),
                cg_relative_residual=ci95([r['cg_relative_residual_mean'] for r in rows]),
                cg_flagged=f"{sum(r['cg_flag'] for r in rows)}/{len(rows)}",
                drift_range=[float(min(r['heldout_teacher_mse'] for r in rows)),
                             float(max(r['heldout_teacher_mse'] for r in rows))],
                embedding_range=[float(min(r['relative_embedding_difference'] for r in rows)),
                                 float(max(r['relative_embedding_difference'] for r in rows))])
        summary['members'][d] = mem
        summary['controls'][d] = {k: {b: ci95([u['controls'][k][b] for u in us]) for b in budgets}
                                  for k in us[0]['controls']}
    summary['pooled'] = pooled(summary)
    summary['unit_time_s'] = {d: ci95([u['times']['unit'] for u in units if u['dataset'] == d]) for d in datasets}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    (Path(out) / 'tables.md').write_text(tables(summary))
    plot(units, out)
    return summary


def pooled(summary):
    """Across tables: mean of per-table means at the middle matched level, interval across tables."""
    out = {}
    for m in BANK_SIZES:
        for budget in ('full', f'l{BUDGET}'):
            cells = [c for c in summary['cells'] if c['m'] == m and c['labels'] == budget]
            for axis in ('diff_at_drift', 'diff_at_embedding'):
                keys = sorted({k for c in cells for k in c[axis]})
                for k in keys:
                    vals = [c[axis][k][1] for c in cells if k in c[axis]]
                    means = [v[0] for v in vals]
                    out[f'{axis}/{k}/m{m}/{budget}'] = dict(
                        pooled=ci95(means), tables=len(vals),
                        above=int(sum(v[0] - v[1] > 0 for v in vals if np.isfinite(v[1]))),
                        below=int(sum(v[0] + v[1] < 0 for v in vals if np.isfinite(v[1]))))
    return out


def fmt(ci, scale=100, digits=1):
    m, h = ci
    if not np.isfinite(m):
        return 'n/a'
    return f'{m * scale:+.{digits}f} ± {h * scale:.{digits}f}' if np.isfinite(h) else f'{m * scale:+.{digits}f}'


def tables(summary):
    L = ['# G1 tables', '',
         'Points = accuracy or R² × 100. Mean over seeds ± 95% t half-width, paired by seed.',
         'Gains are bank minus anchor on the same resplits; "at drift" values are interpolated along each',
         "method's drift-indexed front (held-out teacher MSE, log scale) at three matched levels per table;",
         '"at embedding difference" likewise along ||Z_member − Z_anchor|| / ||Z_anchor||.', '']
    for budget in ('full', f'l{BUDGET}'):
        for m in BANK_SIZES:
            cells = [c for c in summary['cells'] if c['m'] == m and c['labels'] == budget]
            L += [f'## Matched held-out drift, {budget} labels, {m} members', '',
                  '| table | drift level | ' + ' | '.join(f'{k} gain' for k in cells[0]['gain_at_drift'])
                  + ' | ' + ' | '.join(cells[0]['diff_at_drift']) + ' |',
                  '|---|---|' + '---|' * (len(cells[0]['gain_at_drift']) + len(cells[0]['diff_at_drift']))]
            for c in cells:
                for i, lv in enumerate(c['drift_levels']):
                    gains = [fmt(c['gain_at_drift'][k][i]) if k in c['gain_at_drift'] else '' for k in cells[0]['gain_at_drift']]
                    diffs = [fmt(c['diff_at_drift'][k][i]) if k in c['diff_at_drift'] else '' for k in cells[0]['diff_at_drift']]
                    flag = '' if c['drift_levels_common'] else '*'
                    L.append(f"| {c['dataset']} | {lv:.1e}{flag} | " + ' | '.join(gains) + ' | ' + ' | '.join(diffs) + ' |')
            L += ['', f'## Matched embedding difference, {budget} labels, {m} members', '',
                  '| table | rel. emb. diff | ' + ' | '.join(f'{k} gain' for k in cells[0]['gain_at_embedding'])
                  + ' | ' + ' | '.join(cells[0]['diff_at_embedding']) + ' | noisy / random |',
                  '|---|---|' + '---|' * (len(cells[0]['gain_at_embedding']) + len(cells[0]['diff_at_embedding']) + 1)]
            for c in cells:
                for i, lv in enumerate(c['embedding_levels']):
                    gains = [fmt(c['gain_at_embedding'][k][i]) if k in c['gain_at_embedding'] else '' for k in cells[0]['gain_at_embedding']]
                    diffs = [fmt(c['diff_at_embedding'][k][i]) if k in c['diff_at_embedding'] else '' for k in cells[0]['diff_at_embedding']]
                    share = c['noisy_share_of_random'][i]
                    flag = '' if c['embedding_levels_common'] else '*'
                    L.append(f"| {c['dataset']} | {lv:.3f}{flag} | " + ' | '.join(gains) + ' | ' + ' | '.join(diffs)
                             + f" | {share:.2f} |")
            L += ['', f'## Best gain over each grid (not matched) and controls, {budget} labels, {m} members', '',
                  '| table | ' + ' | '.join(cells[0]['best_gain']) + ' | ' + ' | '.join(cells[0]['controls_vs_anchor']) + ' |',
                  '|---|' + '---|' * (len(cells[0]['best_gain']) + len(cells[0]['controls_vs_anchor']))]
            for c in cells:
                L.append(f"| {c['dataset']} | " + ' | '.join(fmt(c['best_gain'][k]) if k in c['best_gain'] else ''
                                                           for k in cells[0]['best_gain'])
                         + ' | ' + ' | '.join(fmt(v) for v in c['controls_vs_anchor'].values()) + ' |')
            L.append('')
    L += ['## Pooled across tables (middle matched level; mean of per-table means ± interval across tables)', '',
          '| comparison | members | labels | pooled | tables | interval above 0 | interval below 0 |',
          '|---|---|---|---|---|---|---|']
    for k, v in summary['pooled'].items():
        axis, comp, m, budget = k.split('/')
        name = ('drift: ' if axis == 'diff_at_drift' else 'emb. diff: ') + comp
        L.append(f"| {name} | {m[1:]} | {budget} | {fmt(v['pooled'])} | {v['tables']} | {v['above']} | {v['below']} |")
    L += ['', '## Chosen regularisation (mean log10 C, or log10 ridge alpha for regression; all m = 4 banks)', '',
          '| table | key | mean ± interval |', '|---|---|---|']
    for d, reg in summary['regularisation'].items():
        for k, v in reg.items():
            L.append(f'| {d} | {k} | {v[0]:.2f} ± {v[1]:.2f} |')
    L += ['', '## Members at 40 steps (all settings pooled)', '',
          '| table | method | held-out teacher MSE | drift range | rel. emb. diff | emb. range | novelty in | novelty out | CG rel. residual | CG > 0.3 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for d, mem in summary['members'].items():
        for meth, v in mem.items():
            L.append(f"| {d} | {meth} | {v['heldout_teacher_mse'][0]:.2e} | {v['drift_range'][0]:.1e}–{v['drift_range'][1]:.1e} | "
                     f"{v['embedding_difference'][0]:.3f} | {v['embedding_range'][0]:.3f}–{v['embedding_range'][1]:.3f} | "
                     f"{v['novelty_in_sample'][0]:.3f} | {v['novelty_out_of_sample'][0]:.3f} | "
                     f"{v['cg_relative_residual'][0]:.2f} | {v['cg_flagged']} |")
    L += ['', '`*` after a level: no common range across all fronts; the level is inside the median range and',
          'fronts that do not reach it are left out of that row.', '']
    return '\n'.join(L)


def plot(units, out=OUT):
    """Gain over anchor (full labels, 4 members) against drift and embedding difference, per table."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    datasets = [d for d in SMALL + STRONG if any(u['dataset'] == d for u in units)]
    colours = {'residual': '#1f77b4', 'logdet': '#2ca02c', 'cka': '#9467bd', 'random': '#7f7f7f',
               'unprojected': '#d62728', 'noisy': '#ff7f0e'}
    for axis, fname in (('drift', 'front_drift.png'), ('embedding_difference', 'front_embedding.png')):
        fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 3.4), squeeze=False)
        for ax, d in zip(axes[0], datasets):
            us = [u for u in units if u['dataset'] == d]
            for meth in list(us[0]['grid']['methods']) + (['noisy'] if axis != 'drift' else []):
                pts = [p for u in us for p in fronts(u, meth, 4, 'full', axis)]
                if pts:
                    x, y = zip(*pts)
                    ax.scatter(x, np.array(y) * 100, s=8, alpha=0.5, color=colours[meth], label=meth)
            ax.set_xscale('log')
            ax.axhline(0, color='k', lw=0.5)
            ax.set_title(d)
            ax.set_xlabel('held-out teacher MSE' if axis == 'drift' else 'relative embedding difference')
        axes[0][0].set_ylabel('gain over anchor (points)')
        axes[0][-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(Path(out) / fname, dpi=110)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=['run', 'analyze'])
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--datasets', nargs='+', default=list(STRONG + SMALL))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args(argv)
    if args.command == 'run':
        jobs = [(d, s, args.out) for d in args.datasets for s in args.seeds]
        with Pool(args.workers) as pool:
            for path in pool.imap_unordered(run_unit, jobs):
                print(path, flush=True)
    analyze(args.out)


if __name__ == '__main__':
    main()
