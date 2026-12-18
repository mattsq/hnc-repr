"""U2: measure factor recovery and few-label utility on the R6 latent world."""
import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import RidgeCV
from torch import nn

from .. import task_prior as tp
from ..residual_banks import fit_adapter
from ..reuse_world import LATENTS, RELATED, features, r2_columns
from . import latent_reuse as lr
from .auxiliary_prediction_bank import adapter_outputs
from .residual_banks import aux_tasks
from .task_prior import BUDGETS, Evaluator

OUT = Path('results/r8_latent_recovery_audit')
WORLDS = ('centre', 'lownl')
WIDTHS = (8, 16)
FIT_ROWS = 20_000
AE_STEPS = 4_000
RFF_WIDTH = 512
BUDGET_KEYS = tuple(map(str, BUDGETS))


def standardise_from(reference, values):
    return (values - reference.mean(0)) / (reference.std(0) + 1e-6)


def matched_correlations(z_train, u_train, z_test, u_test):
    """Assign signed axes on calibration rows and score them on disjoint rows."""
    def correlation(z, u):
        return tp.standardise(z).T @ tp.standardise(u) / len(u)

    calibration = correlation(z_train, u_train)
    coords, factors = linear_sum_assignment(-np.abs(calibration))
    scores = np.zeros(u_train.shape[1])
    scores[factors] = correlation(z_test, u_test)[coords, factors] * np.sign(
        calibration[coords, factors],
    )
    return scores


def nonlinear_view(z, train, seed):
    """Approximate an equal mix of a linear and an RBF kernel."""
    f = RBFSampler(gamma=0.5 / z.shape[1], n_components=RFF_WIDTH, random_state=seed)
    rff = f.fit(z[train]).transform(z)
    return np.concatenate([tp.as_view(z, train), tp.as_view(rff, train)], axis=1)


def fit_denoising_encoder(x_train, x_val, x_eval, width, seed, steps):
    """Fit a bottleneck using only input reconstruction with 20% masking."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 50_000)
    inputs = x_train.shape[1]
    encoder = nn.Sequential(
        nn.Linear(inputs, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(),
        nn.Linear(128, width),
    )
    decoder = nn.Sequential(
        nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 256), nn.GELU(),
        nn.Linear(256, inputs),
    )
    model = nn.Sequential(encoder, decoder)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    val_mask = torch.rand(x_val.shape, generator=rng) < 0.2
    val_input = x_val.masked_fill(val_mask, 0)
    best_loss, best_state, best_step = np.inf, None, 0
    start = perf_counter()
    for step in range(1, steps + 1):
        rows = torch.randint(len(x_train), (256,), generator=rng)
        batch = x_train[rows]
        mask = torch.rand(batch.shape, generator=rng) < 0.2
        loss = (model(batch.masked_fill(mask, 0)) - batch).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 200 == 0 or step == steps:
            with torch.no_grad():
                val_loss = float((model(val_input) - x_val).square().mean())
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                best_state = {key: value.clone() for key, value in encoder.state_dict().items()}
    encoder.load_state_dict(best_state)
    with torch.no_grad():
        z = encoder(x_eval).numpy()
    return z, {'reconstruction_mse': best_loss, 'best_step': best_step,
               'seconds': perf_counter() - start}


def compact_views(x_fit, x_eval, h_fit, h_eval, seed):
    """Fit PCA and ICA on the same input rows with matched output widths."""
    x = standardise_from(x_fit, x_eval)
    xf = standardise_from(x_fit, x_fit)
    h = standardise_from(h_fit, h_eval)
    hf = standardise_from(h_fit, h_fit)
    raw_pca = PCA(n_components=max(WIDTHS), random_state=seed).fit(xf)
    anchor_pca = PCA(n_components=max(WIDTHS), random_state=seed).fit(hf)
    raw_scores = raw_pca.transform(x)
    anchor_scores = anchor_pca.transform(h)
    raw_fit_scores = raw_pca.transform(xf)
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(x.shape[1], max(WIDTHS))))
    views, diagnostics = {}, {}
    for d in WIDTHS:
        views[f'random_{d}'] = x @ q[:, :d]
        views[f'raw_pca_{d}'] = raw_scores[:, :d]
        views[f'anchor_pca_{d}'] = anchor_scores[:, :d]
        ica = FastICA(whiten='unit-variance', random_state=seed, max_iter=1000, tol=0.002)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always', ConvergenceWarning)
            ica.fit(raw_fit_scores[:, :d])
        views[f'raw_ica_{d}'] = ica.transform(raw_scores[:, :d])
        diagnostics[f'raw_ica_{d}'] = {
            'iterations': int(ica.n_iter_),
            'converged': all(not issubclass(msg.category, ConvergenceWarning) for msg in seen),
        }
    return views, diagnostics


def run(world, seed, steps):
    torch.set_num_threads(1)
    full, split = lr.load_world(world, seed)
    fit_rows = split['pretrain'][:FIT_ROWS]
    x_fit = full['x'][fit_rows]
    w, s = lr.compact(full, split)
    del full
    x = w['x']
    train, val, test = (s[key] for key in ('aux', 'aux_val', 'test'))
    anchor = lr._load(world, seed, 16, 'anchor')['model']
    _, embedding, taps = features(anchor, x)
    _, fit_embedding, fit_taps = features(anchor, x_fit)
    layers = np.concatenate([*taps, embedding], axis=1)
    fit_layers = np.concatenate([*fit_taps, fit_embedding], axis=1)
    blocks, diagnostics = compact_views(x_fit.numpy(), x.numpy(), fit_layers, layers, seed)
    del fit_taps, fit_layers
    views = {'raw': x.numpy(), **blocks, 'anchor_embedding': embedding,
             **{f'anchor_tap_{i + 1}': tap for i, tap in enumerate(taps)}, 'anchor_layers': layers}
    for d in WIDTHS:
        name = f'denoising_{d}'
        views[name], diagnostics[name] = fit_denoising_encoder(x_fit, x[val], x, d, seed, steps)
    for count in (6, 24):
        aux = aux_tasks(w, world, seed, count)
        pred, _, _ = tp.aux_readouts(layers, aux[train], train, rows=train)
        views[f'aux_ridge_{count}'] = pred

    # Both references have privileged access to the simulator's factors.
    u = w['u']
    model, diagnostics['factor_supervised'] = fit_adapter(
        x[train].numpy(), u[train], x[val].numpy(), u[val], LATENTS,
        hidden=256, seed=seed, steps=3_000,
    )
    views['factor_supervised'], _ = adapter_outputs(model, x.numpy())
    views['true_factors'] = u

    ev = Evaluator(w, s, seed)
    del ev.draws['full']
    factor_scores = {}
    target_scores = {mode: {} for mode in tp.MODES}
    for name, values in views.items():
        z = tp.standardise(values, train)
        extended = nonlinear_view(z, train, seed)
        entry = {'dims': z.shape[1]}
        for probe, f in (('linear', z), ('rbf_mix', extended)):
            audit_view = tp.as_view(f, train)
            decoder = RidgeCV(alphas=tp.LAMBDAS, alpha_per_target=True)
            decoder.fit(audit_view[train], u[train])
            entry[probe] = r2_columns(decoder.predict(audit_view[test]), u[test]).tolist()
        entry['matched_corr'] = matched_correlations(z[train], u[train], z[test], u[test]).tolist()
        factor_scores[name] = entry
        ev.views = {
            name: tp.as_view(z, train),
            f'{name}_rbf_mix': tp.as_view(extended, train),
        }
        for mode, scores in ev.run({key: [(key, None)] for key in ev.views}).items():
            target_scores[mode].update(scores)
        print(world, seed, name, np.round(np.mean(entry['linear']), 3), flush=True)
    result = {
        'world': world, 'seed': seed, 'fit_rows': len(fit_rows), 'steps': steps,
        'target_factors': list(RELATED[w['config']['relatedness']][1]),
        'diagnostics': diagnostics, 'factor_scores': factor_scores, 'target_scores': target_scores,
    }
    path = OUT / 'raw' / f'{world}_s{seed}_steps{steps}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def analyze():
    groups = {}
    for path in sorted((OUT / 'raw').glob('*.json')):
        row = json.loads(path.read_text())
        groups.setdefault((row['world'], row['steps']), []).append(row)
    if not groups:
        raise SystemExit(f'No runs in {OUT / "raw"}')

    lines = ['# U2 latent recovery audit tables', '',
             'All values are held-out means across seeds. Factor scores average over the '
             'indicated factor subset. Target scores average over eight tasks and 20 paired '
             'label draws. The linear and RBF mixture target probes use the same draws.', '']
    for (world, steps), runs in sorted(groups.items()):
        relevant = runs[0]['target_factors']
        lines += [f'## {world}, {steps} denoising steps, {len(runs)} seeds', '',
                  '| View | Dims | Linear R² all | Linear R² source | Linear R² target | RBF mix R² all | '
                  'RBF mix R² target | Matched coordinate r all | Matched coordinate r target |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name in runs[0]['factor_scores']:
            records = [row['factor_scores'][name] for row in runs]
            dims = records[0]['dims']
            linear, nonlinear, corr = [np.mean([r[k] for r in records], axis=0)
                                       for k in ('linear', 'rbf_mix', 'matched_corr')]
            vals = (linear.mean(), linear[:4].mean(), linear[relevant].mean(), nonlinear.mean(),
                    nonlinear[relevant].mean(), corr.mean(), corr[relevant].mean())
            lines.append(f'| {name} | {dims} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' |')
        for mode, title in (('joint', 'Joint LOO'), ('task', 'Task-wise LOO'),
                            ('evidence', 'Marginal likelihood')):
            lines += ['', f'### Target R² with {title}', '',
                      '| View and kernel | 16 | 32 | 64 | 128 |', '|---|---:|---:|---:|---:|']
            records = [r['target_scores'][mode] for r in runs]
            for name in records[0]:
                values = [np.mean([r[name][b]['r2'] for r in records]) for b in BUDGET_KEYS]
                lines.append(f'| {name} | ' + ' | '.join(f'{v:.3f}' for v in values) + ' |')
        lines.append('')
    (OUT / 'tables.md').write_text('\n'.join(lines))
    print(OUT / 'tables.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    run_parser = commands.add_parser('run')
    run_parser.add_argument('--world', choices=WORLDS, default='centre')
    run_parser.add_argument('--seed', type=int, default=0)
    run_parser.add_argument('--steps', type=int, default=AE_STEPS)
    commands.add_parser('analyze')
    args = parser.parse_args()
    if args.stage == 'run':
        if args.steps < 1:
            parser.error('--steps must be positive')
        run(args.world, args.seed, args.steps)
    else:
        analyze()


if __name__ == '__main__':
    main()
