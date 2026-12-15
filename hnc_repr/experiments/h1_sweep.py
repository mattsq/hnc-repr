"""E1: H1 low-label sweep with nested-tuned frozen linear probes.

For each dataset and seed this driver builds, once:
  * the anchor encoder and an 8-member independently pretrained ensemble,
  * single wider anchors whose embedding matches an (anchor + m)-member bank,
and, per steering objective, one chain of HNC continuation endpoints. Banks of
m members are prefixes of that chain (member k is steered against the anchor
and members 1..k-1, exactly as in `hnc_repr.tabular`), so m = 1, 2, 4, 8 share
construction work.

Every representation is then probed on the same label draws (paired), with
scaling, PCA and C chosen only from the labelled rows. The label pool is the
15% probe-train split and evaluation uses the 15% probe-test split.

Usage:
  python -m hnc_repr.experiments.h1_sweep --datasets synthetic breast-cancer \
      --seeds 0 1 2 3 4 --workers 4 --out results/e1_h1_sweep
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ..core import continuation_step
from ..evaluation import sample_label_budget, tuned_probe
from ..objectives import linear_cka, residual_novelty
from ..tabular import corrupt, functional_model, load_data, preprocess, pretrain, split_indices

DEFAULTS = dict(width=64, embedding=16, pretrain_steps=300, steps=10, steering_size=256,
                cg_steps=12, damping=1e-3, step_size=0.1, tolerance=1e-4, corruption=0.3)


def synthetic_data(n, seed):
    """Same generator as `tabular.load_data('synthetic')`, with a configurable row count."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 20))
    x[:, 8:] += 0.6 * x[:, :4][:, np.arange(12) % 4]
    y = (x[:, 0] * x[:, 1] + np.sin(x[:, 2]) + .3 * x[:, 3] > 0).astype(int)
    return x, y


def load(dataset, seed, min_test=500):
    raw, y = load_data(dataset, None, None, seed)
    if dataset == 'synthetic':
        n = len(raw)
        while len(split_indices(n, seed)[4]) < min_test:
            n *= 2
        if n != len(raw):
            raw, y = synthetic_data(n, seed)
    return raw, np.asarray(y)


def hnc_chain(run, t0, sx, steer, teacher, objective_name, members, cfg, gen):
    """Build `members` sequential HNC endpoints; return thetas, per-member wall time and logs."""
    chain, times, logs = [t0], [], []
    for i in range(members):
        start = time.perf_counter()
        blocks = [run(t, steer)[1].detach() for t in chain]
        existing = torch.cat(blocks, dim=1)

        def objective(t, blocks=blocks, existing=existing):
            z = run(t, steer)[1]
            if objective_name == 'cka':
                return -torch.stack([linear_cka(z, b) for b in blocks]).mean()
            return residual_novelty(z, existing)

        t = t0.clone()
        for s in range(cfg['steps']):
            t, info = continuation_step(
                t, lambda v: run(v, sx)[0], teacher,
                None if s == 0 or objective_name == 'random' else objective,
                damping=cfg['damping'], step_size=cfg['step_size'], cg_steps=cfg['cg_steps'],
                tolerance=cfg['tolerance'], generator=gen)
            logs.append(dict(member=i + 1, step=s, accepted=info['accepted'], drift=info['drift']))
        chain.append(t)
        times.append(time.perf_counter() - start)
    return chain, times, logs


def wide_shape(members, cfg):
    """Embedding = (members + 1) * base embedding; hidden width scaled by sqrt(members + 1)
    so the parameter count roughly tracks the (members + 1) encoders it is compared with."""
    k = members + 1
    return int(round(cfg['width'] * np.sqrt(k))), cfg['embedding'] * k


def run_job(job):
    dataset, seed, objectives, member_grid, budgets, draws, cfg = job
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed + 42)
    raw, y = load(dataset, seed)
    parts = split_indices(len(raw), seed)
    x = preprocess(raw, parts[0])
    pool, steer, hold, tr, te = [x[idx] for idx in parts]
    ytr, yte = y[parts[3]], y[parts[4]]
    steer = steer[:cfg['steering_size']]
    sc, _ = corrupt(steer, pool, cfg['corruption'], gen)
    hc, hm = corrupt(hold, pool, cfg['corruption'], gen)
    sx, hx = torch.cat([steer, sc]), torch.cat([hold, hc])
    mmax = max(member_grid)

    start = time.perf_counter()
    anchor = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'], seed, cfg['corruption'])
    anchor_time = time.perf_counter() - start
    t0, run = functional_model(anchor)
    teacher, hold_teacher = run(t0, sx)[0].detach(), run(t0, hx)[0].detach()

    def embed(model_or_theta, rows):
        with torch.no_grad():
            if isinstance(model_or_theta, torch.Tensor):
                return run(model_or_theta, rows)[1].numpy()
            return model_or_theta(rows)[1].numpy()

    reps = {}  # name -> (train blocks, test blocks, pca dimension or None)
    rtr, rte = tr.numpy(), te.numpy()
    a_tr, a_te = embed(t0, tr), embed(t0, te)
    reps['raw'] = ([rtr], [rte], None)
    reps['anchor'] = ([a_tr], [a_te], None)
    reps['raw+anchor'] = ([rtr, a_tr], [rte, a_te], None)

    timing = {'anchor_pretrain_s': anchor_time, 'independent_pretrain_s': [], 'wide_pretrain_s': {},
              'hnc_member_s': {}}
    ind_tr, ind_te = [a_tr], [a_te]
    for i in range(mmax):
        start = time.perf_counter()
        model = pretrain(pool, cfg['width'], cfg['embedding'], cfg['pretrain_steps'], seed + i + 100,
                         cfg['corruption'])
        timing['independent_pretrain_s'].append(time.perf_counter() - start)
        ind_tr.append(embed(model, tr)); ind_te.append(embed(model, te))
    for m in member_grid:
        # Control: m + 1 exact copies of the anchor. Any gain here is a probe artefact
        # (per-block scaling changes the effective regularisation), not new information.
        reps[f'anchor_dup/m{m}'] = ([a_tr] * (m + 1), [a_te] * (m + 1), None)
        reps[f'independent/m{m}'] = (ind_tr[:m + 1], ind_te[:m + 1], None)
        reps[f'independent_pca/m{m}'] = (ind_tr[:m + 1], ind_te[:m + 1], cfg['embedding'])
        width, emb = wide_shape(m, cfg)
        start = time.perf_counter()
        wide = pretrain(pool, width, emb, cfg['pretrain_steps'], seed + 1000 + m, cfg['corruption'])
        timing['wide_pretrain_s'][m] = time.perf_counter() - start
        reps[f'wide/m{m}'] = ([embed(wide, tr)], [embed(wide, te)], None)

    member_metrics, step_logs = {}, {}
    for obj in objectives:
        chain, times, logs = hnc_chain(run, t0, sx, steer, teacher, obj, mmax, cfg, gen)
        timing['hnc_member_s'][obj] = times
        step_logs[obj] = {'accepted_rate': float(np.mean([l['accepted'] for l in logs])),
                          'final_drift': [l['drift'] for l in logs if l['step'] == cfg['steps'] - 1]}
        mets = []
        with torch.no_grad():
            for t in chain[1:]:
                pred = run(t, hx)[0]
                r, mlog = pred[len(hold):].chunk(2, dim=1)
                mets.append({'heldout_teacher_mse': float((pred - hold_teacher).square().mean()),
                             'heldout_reconstruction_mse': float((r - hold).square().mean()),
                             'heldout_mask_accuracy': float(((mlog > 0) == hm).float().mean()),
                             'relative_weight_distance': float((t - t0).norm() / t0.norm())})
        member_metrics[obj] = mets
        h_tr = [embed(t, tr) for t in chain]; h_te = [embed(t, te) for t in chain]
        for m in member_grid:
            reps[f'hnc:{obj}/m{m}'] = (h_tr[:m + 1], h_te[:m + 1], None)
            reps[f'hnc_pca:{obj}/m{m}'] = (h_tr[:m + 1], h_te[:m + 1], cfg['embedding'])
            reps[f'raw+hnc:{obj}/m{m}'] = ([rtr] + h_tr[:m + 1], [rte] + h_te[:m + 1], None)
    with torch.no_grad():
        anchor_pred = run(t0, hx)[0]
        r, mlog = anchor_pred[len(hold):].chunk(2, dim=1)
        anchor_metrics = {'heldout_reconstruction_mse': float((r - hold).square().mean()),
                          'heldout_mask_accuracy': float(((mlog > 0) == hm).float().mean())}

    results = {}
    for budget in budgets:
        n_draws = 1 if budget is None or budget >= len(ytr) else draws
        per_rep = {name: [] for name in reps}
        for d in range(n_draws):
            rng = np.random.default_rng([seed, d, 0 if budget is None else budget])
            idx = sample_label_budget(ytr, budget, rng)
            for name, (btr, bte, dim) in reps.items():
                per_rep[name].append(tuned_probe([b[idx] for b in btr], bte, ytr[idx], yte,
                                                 dimension=dim, seed=seed))
        key = 'full' if budget is None else str(budget)
        results[key] = {'labels': int(min(len(ytr), budget or len(ytr))), 'draws': n_draws,
                        'metrics': {name: {k: float(np.mean([r[k] for r in rs]))
                                           for k in ('accuracy', 'auroc', 'log_loss', 'c', 'dimension')}
                                    for name, rs in per_rep.items()}}
    return {'dataset': dataset, 'seed': seed, 'config': cfg, 'objectives': list(objectives),
            'member_grid': list(member_grid),
            'split_sizes': dict(zip(['pretrain', 'steer', 'source_holdout', 'probe_train', 'probe_test'],
                                    map(int, map(len, parts)))),
            'timing': timing, 'anchor_metrics': anchor_metrics, 'member_metrics': member_metrics,
            'steps': step_logs, 'results': results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', nargs='+', default=['synthetic', 'breast-cancer'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--objectives', nargs='+', default=['cka', 'residual', 'random'],
                   choices=['cka', 'residual', 'random'])
    p.add_argument('--members', nargs='+', type=int, default=[1, 2, 4, 8])
    p.add_argument('--budgets', nargs='+', default=['16', '32', '64', '128', 'full'])
    p.add_argument('--draws', type=int, default=5, help='label draws per seed and budget (averaged)')
    p.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', default='results/e1_h1_sweep')
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS, steps=args.steps)
    budgets = [None if b == 'full' else int(b) for b in args.budgets]
    jobs = [(d, s, args.objectives, args.members, budgets, args.draws, cfg)
            for d in args.datasets for s in args.seeds]
    out = Path(args.out) / 'raw'
    out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(run_job, jobs):
            path = out / f"{res['dataset']}_seed{res['seed']}.json"
            path.write_text(json.dumps(res, indent=1))
            print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
