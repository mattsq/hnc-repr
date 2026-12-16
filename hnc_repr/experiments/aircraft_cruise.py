"""Aircraft cruise-setting test: does HNC help recover a hidden cruise setting?

Matt's question (2026-12-16): with unlimited cruise sensor rows (temperature,
altitude, gross weight, thrust level, true airspeed, fuel flow), about 1000
evenly spaced labels of the cruise setting (one of four points on the
speed / efficiency curve), and an anchor pretrained to predict TAS and fuel
flow from the other four columns, does HNC help recover the setting?

World: ``hnc_repr.aircraft.simulate`` (a toy physics simulator, see its
docstring). Per seed, flights are split into pretraining flights (unlabelled,
which also supply the steering rows), a labelled period (labels taken at
evenly spaced times) and test flights (unseen aircraft-days; all probes are
scored there).

Anchor: a ``TapNet`` regressor (4 conditions -> standardised TAS and fuel
flow; MSE). HNC preserves its two outputs on 1024 steering rows.

Walks from the anchor (``WALKS``; same solver as K2, 100 steps, the 100-step
endpoint is the member, fixed in advance):

* ``random`` / ``random_big``: projected random directions at the steered
  step size and at 5x (the drift-matched random-walk control; the one whose
  held-out drift is closest to the steered banks is reported as matched),
* ``residual``: label-free novelty against the anchor and earlier members,
* ``steer_l1000`` / ``steer_l256``: few-label readout steering (cross-fitted
  ridge readout of the setting) on the labelled rows of that budget.

Feature sets are probed with the protocol v2 tuned logistic probe at 64, 256
and 1000 labels (three label phases each), plus direct classifiers on the raw
six columns (gradient boosting, MLP) and the anchor-discard gate of PR #22
(``A`` vs ``A+in4`` vs ``A+first`` vs ``A+rand``).

    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.aircraft_cruise build --workers 4
    OMP_NUM_THREADS=1 python -m hnc_repr.experiments.aircraft_cruise probe --workers 4
    python -m hnc_repr.experiments.aircraft_cruise analyze
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import aircraft as ac
from ..evaluation import tuned_probe
from ..latent_factors import TapNet, compare, flat, readout_score, targets, walk
from ..objectives import residual_novelty
from .strong_anchor import ci95

RUNS = Path('runs/aircraft_cruise')        # git-ignored
OUT = Path('results/aircraft_cruise')
SEEDS = (0, 1, 2, 3, 4)
FLIGHTS = 2400
ARCH = dict(width=128, depth=4, rep=32)
ANCHOR_STEPS = 4000
INDEPENDENT = 3
STEERING_ROWS = 1024
SOLVER = dict(relative_damping=1e-3, precondition='jacobi', cg_steps=50, step_size=2.0,
              tolerance=5e-2, restore_steps=6)
STEPS = 100
MATCH_STEPS = 400
BUDGETS = (64, 256, 1000)
PHASES = 3
TEST_ROWS = 6000
# name -> (objective, members, step size multiplier, label budget used for steering)
WALKS = {
    'random': ('random', 3, 1.0, None),
    'random_big': ('random', 3, 10.0, None),
    'residual': ('residual', 3, 1.0, None),
    # Random directions at 10x step, each walk stopped once its held-out drift reaches the
    # mean drift of the residual bank (built after it; up to MATCH_STEPS steps).
    'random_matched': ('matched', 3, 10.0, None),
    'steer_l1000': ('readout', 1, 1.0, 1000),
    'steer_l256': ('readout', 1, 1.0, 256),
}


# ------------------------------------------------------------------ world

class World:
    """Simulated rows, splits and standardised tensors for one seed."""

    def __init__(self, seed, flights=FLIGHTS):
        self.seed = seed
        d = ac.simulate(flights, seed=500 + seed)
        self.d = d
        rng = np.random.default_rng(600 + seed)
        fl = rng.permutation(flights)
        n_pre, n_lab = int(0.7 * flights), int(0.15 * flights)
        groups = {'pretrain': fl[:n_pre], 'labelled': fl[n_pre:n_pre + n_lab],
                  'test': fl[n_pre + n_lab:]}
        self.idx = {k: np.flatnonzero(np.isin(d['flight'], v)) for k, v in groups.items()}
        self.idx['steer'] = rng.permutation(self.idx['pretrain'])[:STEERING_ROWS]
        self.idx['test'] = rng.permutation(self.idx['test'])[:TEST_ROWS]
        x = d['x'].copy()
        ref = x[self.idx['pretrain']]
        self.mu, self.sd = ref.mean(0), ref.std(0)
        self.z = torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)
        self.cond = self.z[:, :4]
        self.out = self.z[:, 4:]
        self.y = d['setting']

    def labels(self, budget, phase):
        """Row indices of ``budget`` evenly spaced labels in the labelled period."""
        lab = self.idx['labelled']
        return lab[ac.evenly_spaced(self.d['time'][lab], budget, phase=phase / PHASES)]


@torch.enable_grad()
def train_regressor(x, y, *, steps=ANCHOR_STEPS, batch=256, lr=1e-3, seed=0, **arch):
    """TapNet with a 2-output linear head trained by MSE (anchor A)."""
    arch = {**ARCH, **arch}
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = TapNet(x.shape[1], arch['width'], arch['depth'], arch['rep'], 'supervised',
               classes=y.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), generator=gen)
        loss = nn.functional.mse_loss(m(x[i])[0], y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return m.eval()


def new_model(seed):
    torch.manual_seed(seed)
    return TapNet(4, ARCH['width'], ARCH['depth'], ARCH['rep'], 'supervised', classes=2).eval()


# ------------------------------------------------------------------ build

def build_unit(args):
    """Anchors and walks for one seed (or one walk of a seed)."""
    seed, what, runs = args
    torch.set_num_threads(1)
    w = World(seed)
    d = Path(runs) / f'seed{seed}'
    d.mkdir(parents=True, exist_ok=True)
    pre = w.idx['pretrain']
    if what == 'anchors':
        info = {}
        for j, name in enumerate(['A'] + [f'A_ind{i}' for i in range(INDEPENDENT)]):
            path = d / f'{name}.pt'
            if not path.exists():
                t0 = time.perf_counter()
                m = train_regressor(w.cond[pre], w.out[pre], seed=1000 * seed + j)
                torch.save(m.state_dict(), path)
                info[name] = {'seconds': time.perf_counter() - t0}
            m = new_model(0)
            m.load_state_dict(torch.load(path))
            with torch.no_grad():
                hold = w.idx['test']
                pred = m(w.cond[hold])[0]
                r2 = 1 - (pred - w.out[hold]).square().mean(0) / w.out[hold].var(0)
            info.setdefault(name, {})['test_r2'] = dict(zip(ac.TARGETS, r2.tolist()))
        (d / 'anchors.json').write_text(json.dumps(info))
        return info
    name = what
    done = d / f'walk_{name}.json'
    if done.exists():
        return json.loads(done.read_text())
    spec, members, mult, budget = WALKS[name]
    m = new_model(0)
    m.load_state_dict(torch.load(d / 'A.pt'))
    theta0, run = flat(m)
    steer = w.cond[w.idx['steer']]
    output = lambda t: run(t, steer)[0]
    target = output(theta0).detach()
    previous = [run(theta0, steer)[1].detach()]
    if spec == 'readout':
        lab = w.labels(budget, 0)
        x_lab, t_lab = w.cond[lab], targets(w.y[lab], 'clf')
    solver = {**SOLVER, 'step_size': SOLVER['step_size'] * mult}
    hold = w.cond[w.idx['test'][:2000]]
    drift = lambda th: float((run(th, hold)[0] - run(theta0, hold)[0]).square().mean() / 2)
    if spec == 'matched':
        return _matched_walk(name, members, seed, d, theta0, output, target, drift, solver)
    logs = []
    for k in range(members):
        if spec == 'random':
            objective = None
        elif spec == 'residual':
            existing = torch.cat(previous, dim=1)
            objective = lambda th, e=existing: residual_novelty(run(th, steer)[1], e)
        else:
            objective = lambda th: readout_score(run(th, x_lab)[1], t_lab)
        gen = torch.Generator().manual_seed(7_000 + 100 * seed + 10 * k + sum(map(ord, name)) % 97)
        t0 = time.perf_counter()
        theta, saved, log = walk(theta0, output, target, objective, steps=STEPS,
                                 checkpoints=(25, STEPS), generator=gen, accept='drift',
                                 state={'generator': torch.Generator().manual_seed(seed + k)},
                                 **solver)
        for step, th in saved.items():
            torch.save(th, d / f'{name}_m{k}_s{step}.pt')
        previous.append(run(theta, steer)[1].detach())
        logs.append({'seconds': time.perf_counter() - t0,
                     'accepted': float(np.mean([r['accepted'] for r in log])),
                     'cg_residual': float(np.mean([r['cg_relative_residual'] for r in log]))})
    out = {'name': name, 'members': members, 'logs': logs}
    done.write_text(json.dumps(out))
    return out


def _matched_walk(name, members, seed, d, theta0, output, target, drift, solver):
    from ..controls import random_bank
    res = [torch.load(d / f'residual_m{k}_s{STEPS}.pt') for k in range(WALKS['residual'][1])]
    goal = float(np.mean([drift(th) for th in res]))
    kw = {k: v for k, v in solver.items() if k not in ('step_size', 'tolerance', 'cg_steps')}
    kw.pop('damping', None)
    t0 = time.perf_counter()
    bank = random_bank(theta0, output, target, members, steps=MATCH_STEPS,
                       step_size=solver['step_size'], tolerance=solver['tolerance'],
                       cg_steps=solver['cg_steps'], accept='drift',
                       generator=torch.Generator().manual_seed(8_000 + seed),
                       drift=drift, target_drift=goal, **kw)
    for k, th in enumerate(bank['members']):
        torch.save(th, d / f'{name}_m{k}_s{STEPS}.pt')
    out = {'name': name, 'members': members, 'target_drift': goal,
           'reached_drift': [drift(th) for th in bank['members']],
           'stopped_at': bank['stopped_at'],
           'logs': [{'seconds': (time.perf_counter() - t0) / members}]}
    (d / f'walk_{name}.json').write_text(json.dumps(out))
    return out


# ------------------------------------------------------------------ probes

def _direct(kind, xtr, ytr, xte, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    folds = StratifiedKFold(min(5, np.bincount(ytr).min()), shuffle=True, random_state=seed)
    if kind == 'gbm':
        est = HistGradientBoostingClassifier(random_state=seed)
        grid = {'learning_rate': [0.05, 0.1], 'max_leaf_nodes': [7, 15, 31],
                'max_iter': [100, 300]}
    else:
        est = make_pipeline(StandardScaler(), MLPClassifier((64, 64), max_iter=2000,
                                                            random_state=seed))
        grid = {'mlpclassifier__alpha': [1e-4, 1e-2, 1e0]}
    g = GridSearchCV(est, grid, cv=folds, n_jobs=1).fit(xtr, ytr)
    return g.predict(xte)


def _score(pred, y):
    return {'accuracy': float((pred == y).mean()),
            'balanced_accuracy': float(np.mean([(pred[y == c] == c).mean()
                                                for c in np.unique(y)]))}


def probe_unit(args):
    seed, runs = args
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore')
    d = Path(runs) / f'seed{seed}'
    path = d / 'probe.json'
    if path.exists():
        return {'seed': seed, 'cached': True}
    w = World(seed)
    rows = np.concatenate([w.idx['labelled'], w.idx['test']])
    pos = {r: i for i, r in enumerate(rows)}
    xc = w.cond[rows]

    def load(name):
        m = new_model(0)
        m.load_state_dict(torch.load(d / f'{name}.pt'))
        return m

    anchor = load('A')
    theta0, run = flat(anchor)
    with torch.no_grad():
        pred, a, taps = anchor(xc, return_taps=True)
        a, first, pred = a.numpy(), taps[0].numpy(), pred.numpy()
        rand4 = new_model(90_000 + seed)(xc)[1].numpy()
        torch.manual_seed(91_000 + seed)
        r6 = TapNet(6, ARCH['width'], ARCH['depth'], ARCH['rep'], 'supervised', 2).eval()
        rand6 = r6(w.z[rows])[1].numpy()
        ind = [load(f'A_ind{i}')(xc)[1].numpy() for i in range(INDEPENDENT)]
    raw6, in4 = w.z[rows].numpy(), xc.numpy()
    resid = raw6[:, 4:] - pred                                # measured minus predicted
    feats = lambda th: run(th, xc)[1].detach().numpy()
    members, diag = {}, {}
    hold = w.cond[w.idx['test'][:2000]]
    for name, (spec, k, mult, budget) in WALKS.items():
        members[name] = []
        for j in range(k):
            th = torch.load(d / f'{name}_m{j}_s{STEPS}.pt')
            members[name].append(feats(th))
            rep = compare(run, th, theta0, hold)
            diag[f'{name}/m{j}'] = {'output_mse': rep['output_mse'],
                                    'novelty_final': rep['novelty_final'],
                                    'cka_final': rep['taps'][-1]['cka'],
                                    'affine_r2_final': rep['taps'][-1]['affine_r2']}
    sets = {
        'anchor': [a], 'in4': [in4], 'raw6': [raw6], 'rand6': [rand6],
        'A+in4': [a, in4], 'A+first': [a, first], 'A+rand4': [a, rand4],
        'A+raw6': [a, raw6], 'raw6+residual': [raw6, resid],
        'A+raw6+residual': [a, raw6, resid],
        'A+independent3': [a] + ind,
        'A+random3': [a] + members['random'], 'A+random_big3': [a] + members['random_big'],
        'A+random_matched3': [a] + members['random_matched'],
        'A+residual3': [a] + members['residual'],
        'residual@100': [members['residual'][0]],
    }
    steered = {'A+steer_l1000': (1000, [a] + members['steer_l1000']),
               'steer_l1000@100': (1000, members['steer_l1000']),
               'A+steer_l256': (256, [a] + members['steer_l256']),
               'steer_l256@100': (256, members['steer_l256'])}
    te = np.array([pos[r] for r in w.idx['test']])
    yte = w.y[w.idx['test']]
    scores = {}
    for b in BUDGETS:
        for ph in range(PHASES):
            lab = w.labels(b, ph)
            tr = np.array([pos[r] for r in lab])
            ytr = w.y[lab]
            key = f'l{b}/p{ph}'
            for name, blocks in sets.items():
                r = tuned_probe([x[tr] for x in blocks], [x[te] for x in blocks], ytr, yte,
                                seed=seed)
                scores.setdefault(name, {})[key] = {'accuracy': r['accuracy']}
            if ph == 0:
                for name, (sb, blocks) in steered.items():
                    if sb == b:
                        r = tuned_probe([x[tr] for x in blocks], [x[te] for x in blocks], ytr,
                                        yte, seed=seed)
                        scores.setdefault(name, {})[key] = {'accuracy': r['accuracy']}
            for kind in ('gbm', 'mlp'):
                for name, x in (('raw6', raw6), ('A+raw6', np.hstack([a, raw6])),
                                ('anchor', a)):
                    if kind == 'gbm' and name == 'anchor':
                        continue
                    p = _direct(kind, x[tr], ytr, x[te], seed)
                    scores.setdefault(f'{kind}:{name}', {})[key] = _score(p, yte)
    # Ceiling: gradient boosting on the raw six columns with every labelled-period row.
    lab = w.idx['labelled']
    tr = np.array([pos[r] for r in lab])
    p = _direct('gbm', raw6[tr], w.y[lab], raw6[te], seed)
    scores['gbm:raw6'][f'l{len(lab)}/all'] = _score(p, yte)
    # Oracle features: true Mach position along the curve (not observable).
    result = {'seed': seed, 'scores': scores, 'diagnostics': diag,
              'class_freq_test': np.bincount(yte, minlength=4).tolist()}
    path.write_text(json.dumps(result))
    return {'seed': seed, 'sets': len(scores)}


# ------------------------------------------------------------------ analyze

def _mean_acc(r, name, budget):
    vals = [v['accuracy'] for k, v in r['scores'].get(name, {}).items()
            if k.startswith(f'l{budget}/')]
    return float(np.mean(vals)) if vals else float('nan')


def analyze(runs=RUNS, out=OUT, seeds=SEEDS):
    res = {s: json.loads((Path(runs) / f'seed{s}' / 'probe.json').read_text())
           for s in seeds if (Path(runs) / f'seed{s}' / 'probe.json').exists()}
    anchors = {s: json.loads((Path(runs) / f'seed{s}' / 'anchors.json').read_text())
               for s in res}
    names = sorted({n for r in res.values() for n in r['scores']})
    table = {}
    for n in names:
        for b in BUDGETS:
            vals = [_mean_acc(r, n, b) for r in res.values()]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                m, h = ci95(vals)
                table.setdefault(n, {})[f'l{b}'] = {'mean': m, 'half_width': h, 'n': len(vals)}
    deltas = {}
    for n in names:
        for b in BUDGETS:
            for ref in ('anchor', 'raw6', 'A+raw6'):
                v = [_mean_acc(r, n, b) - _mean_acc(r, ref, b) for r in res.values()]
                v = [x for x in v if np.isfinite(x)]
                if v and n != ref:
                    m, h = ci95(v)
                    deltas.setdefault(n, {})[f'l{b}-{ref}'] = {'mean': m, 'half_width': h}
    ceiling = [v['accuracy'] for r in res.values() for k, v in r['scores']['gbm:raw6'].items()
               if k.endswith('/all')]
    diag = {}
    for r in res.values():
        for k, v in r['diagnostics'].items():
            walk_name = k.split('/')[0]
            for mk, mv in v.items():
                diag.setdefault(walk_name, {}).setdefault(mk, []).append(mv)
    diag = {k: {mk: float(np.mean(mv)) for mk, mv in v.items()} for k, v in diag.items()}
    summary = {'seeds': sorted(res), 'accuracy': table, 'deltas': deltas,
               'ceiling_gbm_raw6_all_labels': ci95(ceiling) if len(ceiling) > 1 else ceiling,
               'walk_diagnostics': diag,
               'anchor_test_r2': {s: a['A']['test_r2'] for s, a in anchors.items()},
               'class_freq_test': [r['class_freq_test'] for r in res.values()]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    lines = ['| feature set / classifier | ' + ' | '.join(f'{b} labels' for b in BUDGETS)
             + ' | vs anchor @1000 | vs A+raw6 @1000 |', '|---' * (len(BUDGETS) + 3) + '|']
    for n in names:
        row = [f'{table[n][f"l{b}"]["mean"] * 100:.1f} ± {table[n][f"l{b}"]["half_width"] * 100:.1f}'
               if f'l{b}' in table.get(n, {}) and np.isfinite(table[n][f'l{b}']['half_width'])
               else (f'{table[n][f"l{b}"]["mean"] * 100:.1f}' if f'l{b}' in table.get(n, {})
                     else '') for b in BUDGETS]
        dl = []
        for ref in ('anchor', 'A+raw6'):
            x = deltas.get(n, {}).get(f'l1000-{ref}')
            dl.append(f'{x["mean"] * 100:+.1f} ± {x["half_width"] * 100:.1f}' if x else '')
        lines.append(f'| {n} | ' + ' | '.join(row + dl) + ' |')
    lines += ['', '| walk | held-out output MSE (std units²) | novelty of final rep | CKA to anchor |',
              '|---|---|---|---|']
    for k, v in diag.items():
        lines.append(f'| {k} | {v["output_mse"]:.4f} | {v["novelty_final"]:.3f} | '
                     f'{v["cka_final"]:.3f} |')
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('build', 'probe', 'analyze'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--runs', default=str(RUNS))
    p.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    a = p.parse_args()
    if a.stage == 'build':
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(build_unit, [(s, 'anchors', a.runs) for s in a.seeds]):
                print(json.dumps(r), flush=True)
            first = [n for n in WALKS if WALKS[n][0] != 'matched']
            for names in (first, [n for n in WALKS if n not in first]):
                jobs = [(s, n, a.runs) for s in a.seeds for n in names]
                for r in pool.imap_unordered(build_unit, jobs):
                    print(r['name'], json.dumps(r.get('stopped_at')),
                          [round(l['seconds']) for l in r['logs']], flush=True)
    elif a.stage == 'probe':
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(probe_unit, [(s, a.runs) for s in a.seeds]):
                print(json.dumps(r), flush=True)
    else:
        analyze(a.runs, seeds=a.seeds)
        print((OUT / 'tables.md').read_text())


if __name__ == '__main__':
    main()
