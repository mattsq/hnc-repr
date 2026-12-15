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
