"""The standard control set for protocol v2 bank evaluations.

For a bank of the anchor plus ``m`` members, every probe claim is compared with:

* ``anchor``: the anchor alone;
* ``raw``: a linear probe on the preprocessed input columns;
* ``raw+anchor``: raw columns concatenated with the anchor embedding;
* ``duplicate/m{m}``: the anchor repeated ``m + 1`` times (zero drift, zero novelty);
* ``independent/m{m}``: the anchor plus ``m`` independently pretrained encoders;
* ``wide/m{m}``: one encoder pretrained with embedding ``(m + 1) * embedding`` and hidden
  width ``width * sqrt(m + 1)`` (as in E1), matching the bank's embedding dimension.

Representations are lists of blocks, so they can be passed straight to
``probes.probe`` or ``evaluation.tuned_probe``.
"""
import time
import numpy as np
import torch
from .tabular import pretrain


def wide_shape(members, width, embedding):
    """Hidden width and embedding of a single encoder matched to an (anchor + members) bank."""
    k = members + 1
    return int(round(width * np.sqrt(k))), embedding * k


def encoder(model):
    """Map a pretrained ``TabularEncoder`` to ``rows -> numpy embedding``."""
    def embed(x):
        with torch.no_grad():
            return model(x)[1].numpy()
    return embed


def pretrain_independent(pool, members, *, width, embedding, steps, corruption, seed, offset=100):
    """``members`` encoders pretrained with seeds ``seed + offset + i`` (E1/E2 convention)."""
    models, times = [], []
    for i in range(members):
        start = time.perf_counter()
        models.append(pretrain(pool, width, embedding, steps, seed + offset + i, corruption))
        times.append(time.perf_counter() - start)
    return models, times


def pretrain_wide(pool, members, *, width, embedding, steps, corruption, seed, offset=1000):
    """One wider encoder matched to an (anchor + members) bank; seed ``seed + offset + members``."""
    w, e = wide_shape(members, width, embedding)
    start = time.perf_counter()
    model = pretrain(pool, w, e, steps, seed + offset + members, corruption)
    return model, time.perf_counter() - start


def control_set(anchor, raw=None, independent=(), wide=None, member_counts=(2, 4)):
    """Dict of control name -> list of blocks.

    ``anchor`` and ``raw`` are feature arrays (or any block objects);
    ``independent`` is a sequence of member blocks in build order; ``wide`` maps a
    member count to the matching wide-anchor block. Missing pieces are skipped.
    """
    out = {'anchor': [anchor]}
    if raw is not None:
        out['raw'] = [raw]
        out['raw+anchor'] = [raw, anchor]
    for m in member_counts:
        out[f'duplicate/m{m}'] = [anchor] * (m + 1)
        if len(independent) >= m:
            out[f'independent/m{m}'] = [anchor] + list(independent[:m])
        if wide is not None and m in wide:
            out[f'wide/m{m}'] = [wide[m]]
    return out


# ------------------------------------------------------------------ G1: random and noise controls

def random_bank(theta, output, target, members, *, steps, step_size, tolerance, cg_steps=50,
                damping=1e-3, generator=None, snapshots=None, drift=None, target_drift=None,
                **step_kw):
    """A bank of soft-null-space random walks: the standard random-direction control.

    Each of ``members`` walks starts at ``theta`` and takes up to ``steps``
    ``core.continuation_step`` calls with ``objective=None`` (a fresh Gaussian
    direction each step, projected by the same damped Gauss–Newton solve,
    restored and backtracked under ``tolerance``), with the same step settings
    as a steered bank. Walks share ``generator``, drawn in member order, so a
    bank is reproducible from the generator state.

    ``snapshots`` is an optional sequence of step counts at which every walk's
    parameters are recorded (the last step is always recorded). If ``drift``
    (a callable ``theta -> float``, for example held-out teacher MSE) and
    ``target_drift`` are given, a walk stops early once ``drift(theta)`` reaches
    the target, so the bank can be matched to a steered bank's drift; later
    snapshots then repeat the stopping point.

    Returns a dict with ``members`` (final parameters), ``snapshots`` (step
    count -> list of parameters, one per member), ``stopped_at`` (steps taken
    per member) and ``logs`` (per member, per step: accepted, drift, step size,
    CG relative residual).
    """
    from .core import continuation_step
    if (drift is None) != (target_drift is None):
        raise ValueError('pass both drift and target_drift, or neither')
    marks = sorted(set(int(s) for s in (snapshots or ())) | {int(steps)})
    if marks[0] < 1 or marks[-1] > steps:
        raise ValueError('snapshots must lie in 1..steps')
    step_kw.setdefault('diagnostics', True)
    finals, logs, stopped = [], [], []
    snaps = {k: [] for k in marks}
    for _ in range(members):
        t, log, taken = theta.detach().clone(), [], 0
        done = False
        for s in range(1, steps + 1):
            if not done:
                t, info = continuation_step(t, output, target, None, damping=damping,
                                            step_size=step_size, cg_steps=cg_steps,
                                            tolerance=tolerance, generator=generator, **step_kw)
                taken = s
                log.append({k: info.get(k) for k in ('accepted', 'drift', 'step_size',
                                                     'cg_relative_residual')})
                if target_drift is not None and drift(t) >= target_drift:
                    done = True
            if s in snaps:
                snaps[s].append(t)
        finals.append(t)
        logs.append(log)
        stopped.append(taken)
    return {'members': finals, 'snapshots': snaps, 'stopped_at': stopped, 'logs': logs}


def noisy_copies(anchor_embeddings, scale, n, seed):
    """``n`` copies of the anchor embedding with isotropic Gaussian noise; no model change.

    Each copy is ``Z + E`` with ``E`` Gaussian, rescaled so that
    ``||E|| / ||Z|| == scale`` exactly (Frobenius norms over all rows and
    columns), so ``scale`` is the copy's relative embedding difference
    ``||Z_copy - Z_anchor|| / ||Z_anchor||``. Set it to a steered member's
    relative difference to build a noise control matched in embedding change.
    Copies are independent draws from ``numpy.random.default_rng(seed)``.
    """
    z = np.asarray(anchor_embeddings, dtype=float)
    if scale < 0:
        raise ValueError('scale must be non-negative')
    rng = np.random.default_rng(seed)
    norm = np.linalg.norm(z)
    out = []
    for _ in range(n):
        e = rng.standard_normal(z.shape)
        e *= scale * norm / max(np.linalg.norm(e), 1e-30)
        out.append((z + e).astype(np.asarray(anchor_embeddings).dtype, copy=False))
    return out
