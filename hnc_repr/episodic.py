"""T2: episodic pretraining of a representation for few-shot linear probes.

Instead of training a representation to predict auxiliary labels (the R6
frozen bottleneck/adapter) and hoping that few-label probes on it generalise,
train it so that a *ridge probe fitted on a few labelled rows* generalises.

Each training step samples a batch of episodes. An episode is a task ``y``
(an auxiliary task, a source task or a random combination of them, see
``TaskSampler``), a support set of ``s`` rows (``s`` drawn from
``support_sizes``) and a disjoint query set. The representation of the rows is
standardised, a ridge probe is fitted on the support set in closed form with
a fixed penalty (``alphas`` of length one; a grid of penalties switches to
leave-one-out choice on the support set, the rule of the evaluation probe
``reuse_world.ridge_probe_scores``, which stalls training, see
``TRAIN_ALPHA``), and the loss is the
probe's query error relative to the query variance (``1 - R^2``). Gradients
flow through the closed-form solution into the representation (a
leave-one-out choice of penalty is not differentiated).

Two parameterisations share this objective:

* ``EpisodicAdapter``: a linear map or small MLP from frozen anchor features
  (the anchor's concatenated layers) to a ``rep``-dimensional embedding. The
  anchor is unchanged (exact source preservation).
* ``episodic_finetune``: the whole ``TapNet`` encoder, its embedding trained by
  the same objective (no preservation; the fallback if the adapter fails).

An optional supervised term (a linear head on the embedding predicting the
base tasks, as the R6 adapter does) can be mixed in with weight ``sup``.
"""
import time

import numpy as np
import torch
from torch import nn

# Same penalty grid as reuse_world.ridge_probe_scores (scaled by rep / 16 there too).
ALPHAS = np.logspace(-3, 4, 15)
# Training penalty. Choosing the penalty by leave-one-out during training (as the
# evaluation probe does) stalls learning: on an untrained embedding LOO picks the
# largest penalty, the probe is ~0 and the gradient vanishes. A fixed moderate
# penalty (on standardised features) trains well; see tests/test_episodic.py.
TRAIN_ALPHA = 10.0


def standardise(z, eps=1e-6):
    return (z - z.mean(0)) / (z.std(0) + eps)


def loo_alpha(zs, ys, alphas):
    """Index of the penalty with the lowest leave-one-out error of ridge with intercept.

    ``zs`` (s x d) and ``ys`` (s,) are the support features and targets. Uses
    the hat matrix of the centred problem plus the intercept's 1/s term, as
    sklearn's ``RidgeCV`` does for its efficient LOO.
    """
    with torch.no_grad():
        s = zs.shape[0]
        zc = zs - zs.mean(0)
        yc = ys - ys.mean()
        evals, evecs = torch.linalg.eigh(zc @ zc.T)
        evals = evals.clamp_min(0)
        uy = evecs.T @ yc
        best, best_err = 0, float('inf')
        for i, a in enumerate(alphas):
            shrink = evals / (evals + a)
            fit = evecs @ (shrink * uy)
            hdiag = (evecs.square() * shrink).sum(1) + 1.0 / s
            err = float((((yc - fit) / (1 - hdiag).clamp_min(1e-6)).square()).mean())
            if err < best_err:
                best, best_err = i, err
    return best


def ridge_fit(zs, ys, alpha):
    """Closed-form ridge with intercept (differentiable). Returns ``(w, b)``."""
    zm, ym = zs.mean(0), ys.mean()
    zc = zs - zm
    eye = torch.eye(zs.shape[1], dtype=zs.dtype)
    w = torch.linalg.solve(zc.T @ zc + alpha * eye, zc.T @ (ys - ym))
    return w, ym - zm @ w


def episode_loss(z, y, support, query, alphas):
    """Query ``1 - R^2`` of a LOO-tuned ridge probe fitted on ``support`` rows of ``z``."""
    zs, ys = z[support], y[support]
    a = float(alphas[0] if len(alphas) == 1 else alphas[loo_alpha(zs, ys, alphas)])
    w, b = ridge_fit(zs, ys, a)
    pred = z[query] @ w + b
    yq = y[query]
    return (pred - yq).square().mean() / yq.var().clamp_min(1e-6)


class TaskSampler:
    """Sample episode tasks from base tasks ``y`` (rows x k, numpy).

    ``mode``:

    * ``'base'``: one of the base tasks;
    * ``'mix'``: with probability ``p_base`` a base task, otherwise a random
      Gaussian combination of the base tasks (still in their span);
    * ``'mixnl'``: like ``'mix'``, but the combination is passed through
      ``tanh(g * c + b)`` with a random gain ``g`` in [0.5, 2] and offset, so
      the task family includes nonlinear functions of the base tasks.

    Every task is standardised over all rows.
    """

    def __init__(self, y, mode='base', p_base=0.5, seed=0):
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        self.y = standardise(self.y)
        self.mode = mode
        self.p_base = p_base
        self.rng = np.random.default_rng(seed)

    def __call__(self):
        k = self.y.shape[1]
        if self.mode == 'base' or self.rng.random() < self.p_base:
            return self.y[:, self.rng.integers(k)]
        c = torch.as_tensor(self.rng.normal(size=k), dtype=torch.float32)
        t = self.y @ c
        t = (t - t.mean()) / t.std()
        if self.mode == 'mixnl':
            g = float(self.rng.uniform(0.5, 2.0))
            t = torch.tanh(g * t + float(self.rng.normal() * 0.5))
        return (t - t.mean()) / (t.std() + 1e-6)


def _episodes(n, rng, support_sizes, query):
    s = int(rng.choice(support_sizes))
    p = rng.permutation(n)
    return torch.as_tensor(p[:s]), torch.as_tensor(p[s:s + query])


class EpisodicAdapter(nn.Module):
    """Frozen features -> ``rep`` dims (linear, or MLP with ``hidden`` units)."""

    def __init__(self, inputs, rep, hidden=0):
        super().__init__()
        if hidden:
            self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(),
                                      nn.Linear(hidden, rep))
        else:
            self.body = nn.Linear(inputs, rep)

    def forward(self, h):
        return self.body(h)


def _train(embed_fn, params, n_rows, sampler, *, steps, tasks_per_step, support_sizes, query,
           lr, weight_decay, alphas, rep, sup, sup_targets, sup_head, seed, log_every, val_fn):
    """Shared episodic loop. ``embed_fn()`` returns the embedding of all training rows."""
    rng = np.random.default_rng(30_000 + seed)
    groups = [{'params': params, 'weight_decay': weight_decay}]
    if sup_head is not None:
        groups.append({'params': list(sup_head.parameters()), 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    alphas = np.asarray(alphas, dtype=float) * rep / 16
    log, start = [], time.perf_counter()
    for step in range(1, steps + 1):
        z = standardise(embed_fn())
        loss = 0.0
        for _ in range(tasks_per_step):
            y = sampler()
            sup_idx, q_idx = _episodes(n_rows, rng, support_sizes, query)
            loss = loss + episode_loss(z, y, sup_idx, q_idx, alphas)
        loss = loss / tasks_per_step
        total = loss
        if sup and sup_head is not None:
            total = (1 - sup) * loss + sup * (sup_head(z) - sup_targets).square().mean()
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        if log_every and (step % log_every == 0 or step == steps):
            entry = {'step': step, 'episode_loss': float(loss.detach()),
                     'seconds': time.perf_counter() - start}
            if val_fn is not None:
                entry.update(val_fn())
            log.append(entry)
    return log, time.perf_counter() - start


@torch.enable_grad()
def train_episodic_adapter(h, y_tasks, rep, *, hidden=0, mode='base', p_base=0.5,
                           support_sizes=(8, 16, 32, 64, 128), query=256, steps=1500,
                           tasks_per_step=16, lr=1e-3, weight_decay=1e-4, sup=0.0, seed=0,
                           alphas=(TRAIN_ALPHA,), log_every=0, val_fn=None):
    """Train an ``EpisodicAdapter`` on frozen features ``h`` (numpy, rows x f).

    ``y_tasks`` (rows x k) are the base tasks available on these rows (aux
    labels, optionally with source labels). Inputs are standardised; the
    statistics are stored on the adapter (``adapter.mu``, ``adapter.sd``) and
    ``embed`` applies them. If ``val_fn`` is given, it is called every
    ``log_every`` steps with ``embed_fn`` (frozen features -> embedding, numpy)
    and returns a score; the adapter with the best score is returned
    (checkpoint selection, ``info['best_step']``). Returns ``(adapter, info)``.
    """
    torch.manual_seed(seed)
    ht = torch.as_tensor(np.asarray(h), dtype=torch.float32)
    mu, sd = ht.mean(0), ht.std(0) + 1e-6
    ht = (ht - mu) / sd
    model = EpisodicAdapter(ht.shape[1], rep, hidden)
    model.mu, model.sd = mu, sd
    sampler = TaskSampler(y_tasks, mode, p_base, seed)
    head = nn.Linear(rep, sampler.y.shape[1]) if sup else None
    best = {'score': -float('inf'), 'state': None, 'step': 0}

    def checkpoint():
        # Score the current adapter with ``val_fn(embed_fn)`` and keep the best state.
        model.eval()
        with torch.no_grad():
            score = float(val_fn(lambda hh: embed(model, hh)))
        model.train()
        if score > best['score']:
            best.update(score=score, state={k: v.clone() for k, v in model.state_dict().items()})
        return {'val': score}

    log, secs = _train(lambda: model(ht), list(model.parameters()), len(ht), sampler,
                       steps=steps, tasks_per_step=tasks_per_step, support_sizes=support_sizes,
                       query=query, lr=lr, weight_decay=weight_decay, alphas=alphas, rep=rep,
                       sup=sup, sup_targets=sampler.y, sup_head=head, seed=seed,
                       log_every=log_every, val_fn=checkpoint if val_fn else None)
    if best['state'] is not None:
        model.load_state_dict(best['state'])
        best_step = max(log, key=lambda e: e['val'])['step']
    else:
        best_step = steps
    return model.eval(), {'seconds': secs, 'log': log, 'best_step': best_step,
                          'params': sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def embed(adapter, h, chunk=8192):
    h = (torch.as_tensor(np.asarray(h), dtype=torch.float32) - adapter.mu) / adapter.sd
    return torch.cat([adapter(h[i:i + chunk]) for i in range(0, len(h), chunk)]).numpy()


@torch.enable_grad()
def episodic_finetune(model, x, y_tasks, *, mode='base', p_base=0.5,
                      support_sizes=(8, 16, 32, 64, 128), query=256, steps=1500,
                      tasks_per_step=16, lr=3e-4, weight_decay=1e-4, rows_per_step=1024,
                      seed=0, alphas=(TRAIN_ALPHA,), log_every=0, val_fn=None):
    """Train a ``TapNet``'s embedding end to end with the episodic objective (in place).

    Each step embeds a random subset of ``rows_per_step`` rows of ``x`` and
    draws every episode's support and query from that subset. Returns
    ``(model, info)``.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sampler = TaskSampler(y_tasks, mode, p_base, seed)
    rep = model.rep.out_features if hasattr(model, 'rep') else model(x[:2])[1].shape[1]
    full_y = sampler.y
    state = {}

    def embed_rows():
        idx = torch.randperm(len(x), generator=gen)[:rows_per_step]
        state['idx'] = idx
        return model(x[idx])[1]

    class _Sub:  # sampler restricted to the rows embedded this step
        def __call__(self):
            return sampler()[state['idx']]
    model.train()
    log, secs = _train(embed_rows, list(model.parameters()), min(rows_per_step, len(x)), _Sub(),
                       steps=steps, tasks_per_step=tasks_per_step, support_sizes=support_sizes,
                       query=query, lr=lr, weight_decay=weight_decay, alphas=alphas, rep=rep,
                       sup=0.0, sup_targets=full_y, sup_head=None, seed=seed,
                       log_every=log_every, val_fn=val_fn)
    return model.eval(), {'seconds': secs, 'log': log}


def fewshot_score(z_train, y_train, z_eval, y_eval, sizes=(16, 64), repeats=20, seed=0,
                  alphas=ALPHAS):
    """Mean R^2 on ``z_eval`` of LOO-tuned ridge fitted on ``s`` random rows of ``z_train``.

    Used on auxiliary validation rows to select among episodic models (target
    labels never select). Features are standardised over train and eval rows
    together. Returns ``{size: mean R2 over tasks and repeats}``.
    """
    from .reuse_world import ridge_probe_scores
    out = ridge_probe_scores(np.asarray(z_train), np.asarray(y_train), np.asarray(z_eval),
                             np.asarray(y_eval), sizes, resplits=repeats, seed=seed,
                             alphas=alphas)
    return {s: v[0] for s, v in out.items()}
