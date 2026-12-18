"""U1: compare auxiliary predictions and hidden features on the same target draws.

Build anchors with residual_banks nets, then run this module's run and analyze
stages. Auxiliary predictors train on the existing aux split. The MLPs select
checkpoints on aux_val. The target labels are used only for the downstream probe.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import task_prior as tp
from ..residual_banks import fit_adapter
from . import latent_reuse as lr
from .residual_banks import aux_tasks
from .task_prior import BUDGETS, Evaluator, _anchor_features, prior

OUT = Path('results/r8_auxiliary_prediction_bank')
WORLDS = ('centre', 'lowrel')
MEMBERS = 4
WIDTH = 16
COMPARISONS = (
    ('mlp_predictions_mean', 'mlp_predictions_single'),
    ('mlp_predictions_concat', 'mlp_predictions_mean'),
    ('mlp_predictions_concat', 'mlp_embeddings_concat'),
    ('mlp_predictions_mean', 'ridge_predictions'),
    ('mixed_predictions', 'ridge_predictions'),
    ('mixed_prior', 'mixed_stack'),
    ('mixed_prior', 'anchor_layers'),
)
BUDGET_KEYS = tuple(map(str, BUDGETS))


def equal_weight_features(*views):
    """Concatenate unit-energy views so the resulting kernel averages theirs."""
    return np.concatenate(views, axis=1) / np.sqrt(len(views))


def boosted_predictions(x, y, rows, seed):
    """Fit a fixed histogram gradient boosting model per auxiliary outcome."""
    preds = []
    for target in y[rows].T:
        model = HistGradientBoostingRegressor(
            max_iter=200, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        )
        model.fit(x[rows], target)
        preds.append(model.predict(x))
    return np.column_stack(preds)


@torch.no_grad()
def adapter_outputs(model, h):
    normalised = (torch.as_tensor(h, dtype=torch.float32) - model.mu) / model.sd
    preds, embedding = model(normalised)
    return preds.numpy(), embedding.numpy()


def run(world, seed, n_aux, steps):
    torch.set_num_threads(1)
    w, s = lr.compact(*lr.load_world(world, seed))
    _, _, _, h = _anchor_features(world, seed, w)
    x = w['x'].numpy()
    y = aux_tasks(w, world, seed, n_aux)
    train, val = s['aux'], s['aux_val']
    ev = Evaluator(w, s, seed)
    del ev.draws['full']  # this comparison concerns 16 to 128 labels
    diagnostics = {}

    def add_view(name, f):
        ev.views[name] = tp.as_view(tp.standardise(f, train), train)

    def record(name, preds, seconds):
        diagnostics[name] = {
            'aux_val_r2': float(tp.r2_columns(preds[val], y[val]).mean()),
            'seconds': seconds,
        }

    add_view('raw', x)
    add_view('anchor_layers', h)
    start = perf_counter()
    ridge, _, _ = tp.aux_readouts(h, y[train], train, rows=train)
    record('ridge_predictions', ridge, perf_counter() - start)
    add_view('ridge_predictions', ridge)

    start = perf_counter()
    boosted = boosted_predictions(x, y, train, seed)
    record('boosted_predictions', boosted, perf_counter() - start)
    add_view('boosted_predictions', boosted)

    predictions, embeddings = [], []
    for member in range(MEMBERS):
        model, info = fit_adapter(
            h[train], y[train], h[val], y[val], WIDTH,
            hidden=256, seed=seed + 1000 * member, steps=steps,
        )
        preds, embedding = adapter_outputs(model, h)
        predictions.append(preds)
        embeddings.append(embedding)
        record(f'mlp_{member + 1}', preds, info['seconds'])
    add_view('mlp_predictions_single', predictions[0])
    mean_prediction = np.mean(predictions, axis=0)
    record('mlp_predictions_mean', mean_prediction,
           sum(diagnostics[f'mlp_{i + 1}']['seconds'] for i in range(MEMBERS)))
    add_view('mlp_predictions_mean', mean_prediction)
    add_view('mlp_predictions_concat', np.concatenate(predictions, axis=1))
    add_view('mlp_embeddings_concat', np.concatenate(embeddings, axis=1))

    ev.views['mixed_predictions'] = equal_weight_features(
        ev.views['ridge_predictions'], ev.views['boosted_predictions'],
        ev.views['mlp_predictions_mean'],
    )
    ev.views['mixed_stack'] = equal_weight_features(
        ev.views['anchor_layers'], ev.views['mixed_predictions'],
    )
    methods = {name: [(name, None)] for name in ev.views}
    methods['ridge_prior'] = prior('anchor_layers', 'ridge_predictions')
    methods['mixed_prior'] = prior('anchor_layers', 'mixed_predictions')
    methods['boosted_prior'] = prior('raw', 'boosted_predictions')
    scores = ev.run(methods)
    result = {
        'world': world, 'seed': seed, 'aux_tasks': n_aux, 'adapter_steps': steps,
        'diagnostics': diagnostics, 'scores': scores,
    }
    path = OUT / 'raw' / f'{world}_s{seed}_aux{n_aux}_steps{steps}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    tmp.replace(path)


def analyze():
    groups = {}
    for path in sorted((OUT / 'raw').glob('*.json')):
        run = json.loads(path.read_text())
        key = (run['world'], run['aux_tasks'], run['adapter_steps'])
        groups.setdefault(key, []).append(run)
    if not groups:
        raise SystemExit(f'No experiment results found in {OUT / "raw"}')

    lines = ['# U1 auxiliary prediction bank results', '',
             'Target R² averaged over tasks, label draws and seeds. Paired differences '
             'are computed per seed. Joint LOO uses one hyperparameter choice across the '
             'eight target tasks. Task-wise LOO tunes separately for each target.', '']
    for (world, aux, steps), runs in sorted(groups.items()):
        lines += [f'## {world}, {aux} auxiliary tasks, {steps} MLP steps, {len(runs)} seeds', '']
        lines += ['| Auxiliary predictor | Validation R² | Fit seconds |',
                  '|---|---:|---:|']
        for name in runs[0]['diagnostics']:
            diagnostics = [r['diagnostics'][name] for r in runs]
            score = np.mean([d['aux_val_r2'] for d in diagnostics])
            seconds = np.mean([d['seconds'] for d in diagnostics])
            lines.append(f'| {name} | {score:.3f} | {seconds:.1f} |')
        lines.append('')
        for mode, title in (('joint', 'Joint LOO'), ('task', 'Task-wise LOO'),
                            ('evidence', 'Marginal likelihood')):
            lines += [f'### {title}', '', '| Method | 16 | 32 | 64 | 128 |',
                      '|---|---:|---:|---:|---:|']
            scores = [r['scores'][mode] for r in runs]
            for method in scores[0]:
                values = [np.mean([r[method][b]['r2'] for r in scores]) for b in BUDGET_KEYS]
                lines.append(f'| {method} | ' + ' | '.join(f'{v:.3f}' for v in values) + ' |')
            lines.append('')
            if mode != 'joint':
                continue
            lines += ['| Paired difference, mean (SE) | 16 | 32 | 64 | 128 |',
                      '|---|---:|---:|---:|---:|']
            for first, second in COMPARISONS:
                values = []
                for b in BUDGET_KEYS:
                    diffs = np.array([r[first][b]['r2'] - r[second][b]['r2'] for r in scores])
                    se = f'{diffs.std(ddof=1) / np.sqrt(len(diffs)):.3f}' if len(diffs) > 1 else 'n/a'
                    values.append(f'{diffs.mean():+.3f} ({se})')
                lines.append(f'| {first} − {second} | ' + ' | '.join(values) + ' |')
            lines.append('')
    (OUT / 'tables.md').write_text('\n'.join(lines))
    print(OUT / 'tables.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    run_parser = commands.add_parser('run')
    run_parser.add_argument('--world', choices=WORLDS, default='centre')
    run_parser.add_argument('--seed', type=int, default=0)
    run_parser.add_argument('--aux', type=int, choices=(6, 24), default=24)
    run_parser.add_argument('--steps', type=int, default=3000)
    commands.add_parser('analyze')
    args = parser.parse_args()
    if args.stage == 'run':
        if args.steps < 1:
            parser.error('--steps must be positive')
        run(args.world, args.seed, args.aux, args.steps)
    else:
        analyze()


if __name__ == '__main__':
    main()
