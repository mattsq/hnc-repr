"""K5: anchor-centred readouts for low-label use.

Usage:
    python -m hnc_repr.experiments.anchor_prior_probes run --workers 4
    python -m hnc_repr.experiments.anchor_prior_probes analyze

Question: does uniform regularisation over a bank of near-duplicate blocks hide
low-label gains? Every bank is read out four ways (``hnc_repr.readouts``):

* ``standard``: protocol v2 (``evaluation.tuned_probe``; regression
  ``strong_anchor.tuned_ridge(clip=True)``) on [anchor, member 1..4];
* ``two_penalty``: [anchor, novel] with the novel block's weight (equivalently
  its separate penalty) tuned jointly with the global penalty by nested CV;
  "novel" is each member minus its ridge prediction from the anchor, fitted on
  unlabelled rows only;
* ``three_block``: [anchor, raw, novel], raw and anchor sharing one penalty and
  novel with its own;
* ``pca``: the bank compressed to the anchor's width by PCA on unlabelled rows.

The same readouts are applied to the HNC banks and to the controls: an
independent ensemble, a soft-null-space random-walk bank with the same step
settings, and noisy anchor copies matched to the HNC members' embedding change.
Reference probes: anchor, raw, raw + anchor, duplicated anchor and a single
wider anchor (standard), and the anchor and raw + anchor read with the same
weighted transform as the anchor-centred readouts (exact fall-backs).

Settings (banks rebuilt with the existing drivers' anchors and splits):

The random bank is matched to the residual bank's held-out drift (see
``build_random``).

* ``f2``: F2's synthetic cell (small anchor, 10 steps, step 0.2, tolerance 1e-2;
  residual, logdet, random).
* ``e2_40``: E2's 40-step cell on synthetic and breast-cancer (the head-collapse
  case; residual, random).
* ``f3``: F3's strong anchor (20 steps, step 0.1, tolerance 1e-3; residual,
  random) on synthetic and the three tables where F3 found full-label gains
  (adult, digits, california-housing).

All steered and random banks use a converged projection (``cg_steps=50``,
damping 1e-2; mean CG relative residual is logged per member). The small-anchor
settings also carry ``residual_asbuilt``, the residual bank with the original
solver (12 CG steps, damping 1e-3), which is where round 1 and 2 saw gains.
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from ..controls import encoder, noisy_copies, pretrain_independent, pretrain_wide, random_bank
from ..core import continuation_step
from ..evaluation import sample_label_budget, tuned_probe
from ..novelty import novelty_report, relative_difference
from ..objectives import logdet_gain, residual_novelty
from ..pretraining import PretrainConfig, pretrain_strong
from ..readouts import novel_components, pca_compress, three_block, two_penalty, weighted_probe
from ..tabular import corrupt, functional_model
from .h2_pareto import DEFAULTS as H2_DEFAULTS, Context
from .strong_anchor import OUT as F3_OUT, load_task, size_class, tuned_ridge

OUT = Path('results/k5_anchor_prior_probes')
SETTINGS = {
    'f2': dict(anchor='small', tables=('synthetic',), steps=10, step_size=0.2, tolerance=1e-2,
               banks=('residual', 'logdet', 'random', 'residual_asbuilt')),
    'e2_40': dict(anchor='small', tables=('synthetic', 'breast-cancer'), steps=40, step_size=0.2,
                  tolerance=1e-2, banks=('residual', 'random', 'residual_asbuilt')),
    'f3': dict(anchor='strong', tables=('synthetic', 'adult', 'digits', 'california-housing'),
               steps=20, step_size=0.1, tolerance=1e-3, banks=('residual', 'random')),
}
COMMON = dict(members=4, cg_steps=50, damping=1e-2, asbuilt_cg_steps=12, asbuilt_damping=1e-3,
              repeats=10, budgets=(16, 64, 256), unlabelled_rows=2000, probe_cap=4000,
              steering_size=256, corruption=0.3, random_step_factor=10, random_step_cap=2)
SEEDS = range(5)
CONTROL_BANKS = ('independent', 'noisy')
READOUTS = ('standard', 'two_penalty', 'three_block', 'pca')


# ------------------------------------------------------------------ data and anchors

class Unit:
    """Rows, anchor, teacher and helpers for one (setting, table, seed)."""

    def __init__(self, setting, table, seed):
        torch.set_num_threads(1)
        self.setting, self.table, self.seed = setting, table, seed
        self.cfg = cfg = {**COMMON, **SETTINGS[setting]}
        self.times = {}
        rng = np.random.default_rng(seed + 5005)
        start = time.perf_counter()
        if cfg['anchor'] == 'small':
            ctx = Context(table, seed, dict(H2_DEFAULTS))
            self.task = 'classification'
            self.pool, self.steer, self.sx, self.hx = ctx.pool, ctx.steer, ctx.sx, ctx.hx
            self.oos = ctx.oos
            self.run, self.t0, self.teacher, self.hold_teacher = (ctx.run, ctx.t0, ctx.teacher,
                                                                  ctx.hold_teacher)
            self.probe_x, self.probe_y = ctx.probe_x, np.asarray(ctx.probe_y)
            self.gen_state = ctx.gen_state
            self.times['anchor'] = ctx.pretrain_time
        else:
            task = load_task(table, seed)
            self.task = task['task']
            sel = json.loads((F3_OUT / 'stage1' / 'selection.json').read_text())
            self.recipe = PretrainConfig(**sel[size_class(task['rows'])]['config'])
            parts, x = task['parts'], task['x']
            self.pool = x[parts[0]]
            self.steer = x[parts[1]][:cfg['steering_size']]
            hold = x[parts[2]]
            self.oos = torch.cat([self.pool, hold])
            gen = torch.Generator().manual_seed(seed + 42)
            sc, _ = corrupt(self.steer, self.pool, cfg['corruption'], gen)
            hc, _ = corrupt(hold, self.pool, cfg['corruption'], gen)
            self.sx, self.hx = torch.cat([self.steer, sc]), torch.cat([hold, hc])
            self.gen_state = gen.get_state()
            model, _ = pretrain_strong(self.pool, self.recipe, seed=seed)
            self.times['anchor'] = time.perf_counter() - start
            self.t0, self.run = functional_model(model)
            with torch.no_grad():
                self.teacher, self.hold_teacher = self.run(self.t0, self.sx)[0], self.run(self.t0, self.hx)[0]
            idx = np.concatenate([parts[3], parts[4]])
            if len(idx) > cfg['probe_cap']:
                idx = np.sort(rng.choice(idx, cfg['probe_cap'], replace=False))
            self.probe_x, self.probe_y = x[idx], np.asarray(task['y'])[idx]
        n_unl = min(cfg['unlabelled_rows'], len(self.pool))
        self.unl_x = self.pool[torch.as_tensor(np.sort(rng.choice(len(self.pool), n_unl, replace=False)))]
        self.splits = make_splits(self.probe_y, self.task, seed, cfg['repeats'], cfg['budgets'])

    def generator(self):
        g = torch.Generator()
        g.set_state(self.gen_state.clone())
        return g

    @torch.no_grad()
    def feats(self, theta):
        return self.run(theta, self.probe_x)[1].numpy(), self.run(theta, self.unl_x)[1].numpy()

    @torch.no_grad()
    def drift(self, theta):
        return float((self.run(theta, self.hx)[0] - self.hold_teacher).square().mean())

    def pretrain_controls(self):
        """Independent ensemble of ``members`` and one wider anchor (embedding x members+1)."""
        cfg, m = self.cfg, self.cfg['members']
        start = time.perf_counter()
        if cfg['anchor'] == 'small':
            kw = dict(width=H2_DEFAULTS['width'], embedding=H2_DEFAULTS['embedding'],
                      steps=H2_DEFAULTS['pretrain_steps'], corruption=H2_DEFAULTS['corruption'],
                      seed=self.seed)
            models, _ = pretrain_independent(self.pool, m, **kw)
            wide, _ = pretrain_wide(self.pool, m, **kw)
        else:
            models = [pretrain_strong(self.pool, self.recipe, seed=self.seed + 100 + i)[0]
                      for i in range(m)]
            wide = pretrain_strong(self.pool, self.recipe, seed=self.seed,
                                   embedding=self.recipe.embedding * (m + 1))[0]
        self.times['controls'] = time.perf_counter() - start
        both = lambda mod: (encoder(mod)(self.probe_x), encoder(mod)(self.unl_x))  # noqa: E731
        return [both(mod) for mod in models], both(wide)


def make_splits(y, task, seed, repeats, budgets):
    """``repeats`` 50/50 resplits (stratified for classification) with label subsets per budget.

    Each split is ``(train, test, {budget: rows})``; ``'full'`` is the whole train
    half, and a budget at or above the train size is left out. Classification
    subsets cover every class (``evaluation.sample_label_budget``, two rows per
    class where the budget allows, else one).
    """
    rng = np.random.default_rng(seed + 7919)
    y = np.asarray(y)
    out = []
    for _ in range(repeats):
        if task == 'classification':
            train, test = [], []
            for c in np.unique(y):
                idx = rng.permutation(np.flatnonzero(y == c))
                half = len(idx) // 2
                train.append(idx[:half])
                test.append(idx[half:])
            train, test = rng.permutation(np.concatenate(train)), np.sort(np.concatenate(test))
        else:
            p = rng.permutation(len(y))
            train, test = p[:len(y) // 2], np.sort(p[len(y) // 2:])
        subsets = {'full': np.sort(train)}
        k = len(np.unique(y)) if task == 'classification' else 0
        for b in budgets:
            if b >= len(train):
                continue
            if task == 'classification':
                per = 2 if b >= 2 * k else 1
                subsets[f'l{b}'] = train[sample_label_budget(y[train], b, rng, min_per_class=per)]
            else:
                subsets[f'l{b}'] = np.sort(rng.permutation(train)[:b])
        out.append((train, test, subsets))
    return out


# ------------------------------------------------------------------ banks

def build_chain(u, method, cg_steps, damping):
    """F2/F3-style chain: each member steered against the anchor and earlier members."""
    cfg, run = u.cfg, u.run
    gen = u.generator()
    output = lambda v: run(v, u.sx)[0]  # noqa: E731
    embed = lambda t: (lambda x: run(t, x)[1])  # noqa: E731
    members, logs = [u.t0], []
    for i in range(cfg['members']):
        start = time.perf_counter()
        with torch.no_grad():
            blocks = [run(t, u.steer)[1] for t in members]
        existing = torch.cat(blocks, dim=1)

        def objective(t, existing=existing):
            z = run(t, u.steer)[1]
            return logdet_gain(z, existing) if method == 'logdet' else residual_novelty(z, existing)
        t, steps = u.t0.clone(), []
        for s in range(cfg['steps']):
            t, info = continuation_step(t, output, u.teacher, None if s == 0 else objective,
                                        damping=damping, step_size=cfg['step_size'],
                                        cg_steps=cg_steps, tolerance=cfg['tolerance'],
                                        generator=gen, diagnostics=True)
            steps.append(info)
        logs.append(member_log(u, t, members, steps, time.perf_counter() - start))
        members.append(t)
    return members[1:], logs


def member_log(u, t, previous, steps, wall):
    embed = lambda th: (lambda x: u.run(th, x)[1])  # noqa: E731
    nov = novelty_report(embed(t), [embed(p) for p in previous], u.steer, u.oos)
    with torch.no_grad():
        anchor_oos = u.run(u.t0, u.oos)[1]
        z = u.run(t, u.oos)[1]
    return dict(wall_time=wall, accepted_steps=int(sum(bool(s['accepted']) for s in steps)),
                cg_relative_residual_mean=float(np.nanmean([s.get('cg_relative_residual', np.nan)
                                                            for s in steps])),
                heldout_teacher_mse=u.drift(t),
                novelty_vs_anchor_out_of_sample=float(residual_novelty(z, anchor_oos)),
                **nov)


def build_random(u, target_drift):
    """Soft-null-space random walks matched to the residual bank's held-out drift.

    At the steered banks' step size a random walk barely moves (relative
    embedding change about 0.05 after 40 steps on breast-cancer, against 1 to 2
    for residual steering), so each walk takes steps ``random_step_factor``
    times larger, for up to ``random_step_cap`` times as many steps, and stops
    once its held-out teacher MSE reaches the residual bank's mean.
    """
    cfg = u.cfg
    start = time.perf_counter()
    res = random_bank(u.t0, lambda v: u.run(v, u.sx)[0], u.teacher, cfg['members'],
                      steps=cfg['steps'] * cfg['random_step_cap'],
                      step_size=cfg['step_size'] * cfg['random_step_factor'],
                      tolerance=cfg['tolerance'], cg_steps=cfg['cg_steps'], damping=cfg['damping'],
                      generator=u.generator(), drift=u.drift, target_drift=target_drift)
    wall = (time.perf_counter() - start) / cfg['members']
    logs = []
    for t, log in zip(res['members'], res['logs'], strict=True):
        logs.append(member_log(u, t, [u.t0], [dict(accepted=s['accepted'],
                                                   cg_relative_residual=s['cg_relative_residual'])
                                              for s in log], wall))
    for log, n in zip(logs, res['stopped_at'], strict=True):
        log['steps_taken'] = int(n)
    return res['members'], logs


# ------------------------------------------------------------------ readouts

def score(u, readout, anchor, members, raw):
    """Per-split scores of one readout for every label budget.

    ``anchor``, ``raw`` are (probe, unlabelled) pairs; ``members`` a list of them.
    """
    task, y = u.task, u.probe_y
    metric = 'accuracy' if task == 'classification' else 'r2'
    a, r = anchor[0], raw[0]
    if readout in ('two_penalty', 'three_block'):
        novel, _ = novel_components(anchor[1], [m[1] for m in members], a, [m[0] for m in members])
    if readout == 'pca':
        comp = pca_compress([anchor[1]] + [m[1] for m in members],
                            [a] + [m[0] for m in members], a.shape[1], seed=u.seed)
    out, weights = {}, {}
    for train, test, subsets in u.splits:
        for name, tr in subsets.items():
            if readout == 'standard':
                blocks = [a] + [m[0] for m in members]
                if task == 'classification':
                    res = tuned_probe([b[tr] for b in blocks], [b[test] for b in blocks], y[tr],
                                      y[test], seed=u.seed)
                else:
                    res = tuned_ridge([b[tr] for b in blocks], [b[test] for b in blocks], y[tr],
                                      y[test], clip=True)
            elif readout == 'pca':
                if task == 'classification':
                    res = tuned_probe([comp[tr]], [comp[test]], y[tr], y[test], seed=u.seed)
                else:
                    res = tuned_ridge([comp[tr]], [comp[test]], y[tr], y[test], clip=True)
            elif readout == 'two_penalty':
                res = two_penalty(a[tr], novel[tr], a[test], novel[test], y[tr], y[test], task=task,
                                  seed=u.seed)
            elif readout == 'three_block':
                res = three_block(r[tr], a[tr], novel[tr], r[test], a[test], novel[test], y[tr],
                                  y[test], task=task, raw_weights=(1.0,), seed=u.seed)
            elif readout == 'anchor_weighted':
                res = weighted_probe([a[tr]], [a[test]], y[tr], y[test], modes=('standard',),
                                     grids=((1.0,),), task=task, seed=u.seed)
            elif readout == 'raw_anchor_weighted':
                res = weighted_probe([a[tr], r[tr]], [a[test], r[test]], y[tr], y[test],
                                     modes=('standard', 'standard'), grids=((1.0,), (1.0,)),
                                     task=task, seed=u.seed)
            else:
                raise ValueError(readout)
            out.setdefault(name, []).append(res[metric])
            if 'weights' in res:
                weights.setdefault(name, []).append(res['weights'][-1])
    return out, weights


def run_unit(args):
    setting, table, seed, out = args
    path = Path(out) / 'raw' / f'{setting}_{table}_s{seed}.json'
    if path.exists():
        return str(path)
    warnings.filterwarnings('ignore')
    t_start = time.perf_counter()
    u = Unit(setting, table, seed)
    cfg = u.cfg
    anchor = u.feats(u.t0)
    raw = (u.probe_x.numpy(), u.unl_x.numpy())
    banks, logs = {}, {}
    for name in cfg['banks']:
        start = time.perf_counter()
        if name == 'random':
            target = float(np.mean([m['heldout_teacher_mse'] for m in logs['residual']]))
            thetas, logs[name] = build_random(u, target)
        elif name == 'residual_asbuilt':
            thetas, logs[name] = build_chain(u, 'residual', cfg['asbuilt_cg_steps'],
                                             cfg['asbuilt_damping'])
        else:
            thetas, logs[name] = build_chain(u, name, cfg['cg_steps'], cfg['damping'])
        u.times[f'bank_{name}'] = time.perf_counter() - start
        banks[name] = [u.feats(t) for t in thetas]
    independent, wide = u.pretrain_controls()
    banks['independent'] = independent
    scale = float(np.mean([relative_difference(m[0], anchor[0]) for m in banks['residual']]))
    stacked = np.concatenate([anchor[0], anchor[1]])
    copies = noisy_copies(stacked, scale, cfg['members'], seed + 77)
    banks['noisy'] = [(c[:len(anchor[0])], c[len(anchor[0]):]) for c in copies]
    # Label-free bank diagnostics on probe rows: residual variance fraction per member.
    novel_info = {}
    for name, members in banks.items():
        _, info = novel_components(anchor[1], [m[1] for m in members], anchor[0],
                                   [m[0] for m in members])
        novel_info[name] = dict(info, relative_difference=[relative_difference(m[0], anchor[0])
                                                           for m in members])
    start = time.perf_counter()
    scores, weights = {}, {}
    refs = {'anchor': [], 'raw': [], 'raw+anchor': [], 'duplicate': [anchor] * cfg['members'],
            'wide': None}
    for name in ('anchor', 'raw', 'raw+anchor', 'duplicate', 'wide'):
        if name == 'raw':
            s, _ = score(u, 'standard', raw, [], raw)
        elif name == 'raw+anchor':
            s, _ = score(u, 'standard', raw, [anchor], raw)
        elif name == 'wide':
            s, _ = score(u, 'standard', wide, [], raw)
        else:
            s, _ = score(u, 'standard', anchor, refs[name], raw)
        scores[name] = {'standard': s}
    scores['anchor']['weighted'] = score(u, 'anchor_weighted', anchor, [], raw)[0]
    scores['raw+anchor']['weighted'] = score(u, 'raw_anchor_weighted', anchor, [], raw)[0]
    for name, members in banks.items():
        scores[name], weights[name] = {}, {}
        for readout in READOUTS:
            scores[name][readout], w = score(u, readout, anchor, members, raw)
            if w:
                weights[name][readout] = w
    u.times['probes'] = time.perf_counter() - start
    u.times['unit'] = time.perf_counter() - t_start
    result = dict(setting=setting, table=table, seed=seed, task=u.task, cfg=cfg,
                  probe_rows=int(len(u.probe_y)), unlabelled_rows=int(len(u.unl_x)),
                  steering_rows=int(len(u.steer)), parameters=int(u.t0.numel()),
                  noisy_scale=scale, members=logs, novel=novel_info, scores=scores,
                  novel_weights=weights, times=u.times)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f'{setting} {table} s{seed} done in {u.times["unit"]:.0f}s', flush=True)
    return str(path)


def units(out):
    order = ('adult', 'california-housing', 'digits', 'synthetic', 'breast-cancer')
    jobs = [(s, t, seed, str(out)) for s, spec in SETTINGS.items() for t in spec['tables']
            for seed in SEEDS]
    return sorted(jobs, key=lambda j: (SETTINGS[j[0]]['anchor'] != 'strong', order.index(j[1]), j[2]))


# ------------------------------------------------------------------ analysis

def ci95(values):
    from scipy.stats import t as student
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return dict(mean=m, lo=float('nan'), hi=float('nan'), n=len(v))
    h = float(student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return dict(mean=m, lo=m - h, hi=m + h, n=len(v))


def unit_mean(result, rep, readout, budget):
    vals = result['scores'].get(rep, {}).get(readout, {}).get(budget)
    return None if vals is None else float(np.mean(vals))


COMPARISONS = (
    # (label, (rep, readout), (rep, readout)) ; '{b}' is the bank being compared
    ('{b} two_penalty - anchor', ('{b}', 'two_penalty'), ('anchor', 'weighted')),
    ('{b} standard - anchor', ('{b}', 'standard'), ('anchor', 'standard')),
    ('{b} two_penalty - {b} standard', ('{b}', 'two_penalty'), ('{b}', 'standard')),
    ('{b} two_penalty - independent two_penalty', ('{b}', 'two_penalty'), ('independent', 'two_penalty')),
    ('{b} two_penalty - random two_penalty', ('{b}', 'two_penalty'), ('random', 'two_penalty')),
    ('{b} two_penalty - noisy two_penalty', ('{b}', 'two_penalty'), ('noisy', 'two_penalty')),
    ('{b} three_block - raw+anchor', ('{b}', 'three_block'), ('raw+anchor', 'weighted')),
    ('{b} three_block - independent three_block', ('{b}', 'three_block'), ('independent', 'three_block')),
    ('{b} pca - anchor', ('{b}', 'pca'), ('anchor', 'standard')),
    ('{b} two_penalty - wide', ('{b}', 'two_penalty'), ('wide', 'standard')),
)
BUDGETS = ('l16', 'l64', 'l256', 'full')


def analyze(out=OUT):
    out = Path(out)
    results = [json.loads(p.read_text()) for p in sorted((out / 'raw').glob('*.json'))]
    groups = {}
    for r in results:
        groups.setdefault((r['setting'], r['table']), []).append(r)
    summary = {}
    for (setting, table), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r['seed'])
        reps = [k for k in rs[0]['scores']]
        g = dict(seeds=[r['seed'] for r in rs], task=rs[0]['task'], means={}, diffs={},
                 novel={}, weights={}, diagnostics={})
        for rep in reps:
            for readout in rs[0]['scores'][rep]:
                for b in BUDGETS:
                    vals = [unit_mean(r, rep, readout, b) for r in rs]
                    if None not in vals:
                        g['means'][f'{rep}|{readout}|{b}'] = ci95(vals)
        hnc_banks = [b for b in SETTINGS[setting]['banks'] if b != 'random'] + ['random',
                                                                               'independent']
        for bank in hnc_banks:
            for label, (ra, ka), (rb, kb) in COMPARISONS:
                ra, rb = ra.format(b=bank), rb.format(b=bank)
                if ra == rb and ka == kb:
                    continue
                for b in BUDGETS:
                    va = [unit_mean(r, ra, ka, b) for r in rs]
                    vb = [unit_mean(r, rb, kb, b) for r in rs]
                    if None in va or None in vb:
                        continue
                    g['diffs'][f'{label.format(b=bank)}|{b}'] = ci95(np.subtract(va, vb))
        for bank in rs[0]['novel']:
            g['novel'][bank] = dict(
                novel_variance_fraction=ci95([np.mean(r['novel'][bank]['novel_variance_fraction'])
                                              for r in rs]),
                relative_difference=ci95([np.mean(r['novel'][bank]['relative_difference'])
                                          for r in rs]))
            for b in BUDGETS:
                w = [x for r in rs for x in r['novel_weights'].get(bank, {}).get('two_penalty', {})
                     .get(b, [])]
                if w:
                    g['weights'][f'{bank}|{b}'] = dict(nonzero=float(np.mean(np.asarray(w) > 0)),
                                                      median=float(np.median(w)))
        for bank, logs in rs[0]['members'].items():
            keys = ('heldout_teacher_mse', 'cg_relative_residual_mean', 'accepted_steps',
                    'novelty_out_of_sample', 'novelty_vs_anchor_out_of_sample', 'wall_time')
            g['diagnostics'][bank] = {k: float(np.mean([np.mean([m[k] for m in r['members'][bank]])
                                                        for r in rs])) for k in keys}
        summary[f'{setting}/{table}'] = g
    # Pool the strong-anchor tables: mean of per-table means, interval across tables.
    pooled = {}
    f3 = [k for k in summary if k.startswith('f3/')]
    if len(f3) > 1:
        labels = set.intersection(*[set(summary[k]['diffs']) for k in f3])
        for lab in sorted(labels):
            per = [summary[k]['diffs'][lab] for k in f3]
            c = ci95([p['mean'] for p in per])
            c.update(up=sum(p['lo'] > 0 for p in per), down=sum(p['hi'] < 0 for p in per))
            pooled[lab] = c
    summary['f3/pooled'] = pooled
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    (out / 'tables.md').write_text(markdown(summary))
    return summary


def fmt(c, scale=100):
    if c is None:
        return '-'
    if np.isnan(c['lo']):
        return f"{c['mean'] * scale:+.1f}"
    return f"{c['mean'] * scale:+.1f} [{c['lo'] * scale:+.1f}, {c['hi'] * scale:+.1f}]"


def markdown(summary):
    lines = ['# K5 tables (generated by `anchor_prior_probes analyze`)', '',
             'Points (accuracy x 100 or R² x 100); paired differences over seeds with 95% t-intervals.', '']
    for key, g in summary.items():
        if key == 'f3/pooled':
            continue
        lines += [f'## {key} ({g["task"]}, seeds {g["seeds"]})', '',
                  '| bank | novel variance fraction | relative embedding change | held-out teacher MSE | CG residual | novelty vs anchor (oos) |',
                  '|---|---|---|---|---|---|']
        for bank, n in g['novel'].items():
            d = g['diagnostics'].get(bank, {})
            lines.append(f"| {bank} | {n['novel_variance_fraction']['mean']:.3f} | "
                         f"{n['relative_difference']['mean']:.3f} | "
                         f"{d.get('heldout_teacher_mse', float('nan')):.2e} | "
                         f"{d.get('cg_relative_residual_mean', float('nan')):.3f} | "
                         f"{d.get('novelty_vs_anchor_out_of_sample', float('nan')):.3f} |")
        lines += ['', '| comparison | ' + ' | '.join(BUDGETS) + ' |', '|---|' + '---|' * len(BUDGETS)]
        labels = sorted({k.rsplit('|', 1)[0] for k in g['diffs']})
        for lab in labels:
            lines.append(f'| {lab} | ' + ' | '.join(fmt(g['diffs'].get(f'{lab}|{b}')) for b in BUDGETS) + ' |')
        lines += ['', '| bank | ' + ' | '.join(f'share novel weight > 0 ({b})' for b in BUDGETS) + ' |',
                  '|---|' + '---|' * len(BUDGETS)]
        for bank in g['novel']:
            lines.append(f'| {bank} | ' + ' | '.join(
                f"{g['weights'][f'{bank}|{b}']['nonzero']:.2f}" if f'{bank}|{b}' in g['weights'] else '-'
                for b in BUDGETS) + ' |')
        lines += ['', '| representation | readout | ' + ' | '.join(BUDGETS) + ' |',
                  '|---|---|' + '---|' * len(BUDGETS)]
        keys = sorted({k.rsplit('|', 1)[0] for k in g['means']})
        for k in keys:
            rep, readout = k.split('|')
            lines.append(f'| {rep} | {readout} | ' + ' | '.join(
                f"{g['means'][f'{k}|{b}']['mean'] * 100:.1f}" if f'{k}|{b}' in g['means'] else '-'
                for b in BUDGETS) + ' |')
        lines.append('')
    pooled = summary.get('f3/pooled', {})
    if pooled:
        lines += ['## f3 pooled over tables (mean of per-table means; interval across tables; tables with interval above / below zero)', '',
                  '| comparison | budget | pooled | up / down |', '|---|---|---|---|']
        for lab, c in pooled.items():
            name, b = lab.rsplit('|', 1)
            lines.append(f"| {name} | {b} | {fmt(c)} | {c['up']} / {c['down']} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'analyze', 'one'))
    p.add_argument('--out', default=str(OUT))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--unit', nargs=3, metavar=('SETTING', 'TABLE', 'SEED'))
    a = p.parse_args(argv)
    if a.command == 'one':
        print(run_unit((a.unit[0], a.unit[1], int(a.unit[2]), a.out)))
    elif a.command == 'run':
        jobs = units(a.out)
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for path in pool.imap_unordered(run_unit, jobs):
                print(path, flush=True)
        analyze(a.out)
    else:
        analyze(a.out)


if __name__ == '__main__':
    main()
