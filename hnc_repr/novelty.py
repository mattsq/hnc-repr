"""Residual novelty measured on rows disjoint from the steering rows.

Steering on a novelty score inflates that same score on the steering rows
(E2: 1.2x to 1.9x for novelty-seeking objectives, up to 3x on breast-cancer),
so protocol v2 reports novelty on held-out rows and keeps the in-sample value
only as a diagnostic.
"""
import numpy as np
import torch
from .objectives import residual_novelty


def check_disjoint(steering_index, heldout_index):
    """Raise if any held-out row index is also a steering row index."""
    overlap = np.intersect1d(np.asarray(steering_index), np.asarray(heldout_index))
    if len(overlap):
        raise ValueError(f'{len(overlap)} held-out rows are also steering rows')


@torch.no_grad()
def novelty(member, previous, rows, ridge=1e-3):
    """``residual_novelty`` of ``member(rows)`` against the concatenated ``previous`` embeddings.

    ``member`` and each entry of ``previous`` map a row tensor to an embedding tensor.
    """
    if not previous:
        raise ValueError('novelty needs at least one previous member')
    z = member(rows)
    existing = torch.cat([p(rows) for p in previous], dim=1)
    return float(residual_novelty(z, existing, ridge=ridge))


@torch.no_grad()
def novelty_report(member, previous, steering_rows, heldout_rows, *, steering_index=None,
                   heldout_index=None, ridge=1e-3):
    """In-sample (steering rows) and out-of-sample (disjoint rows) novelty, and their ratio.

    Pass row indices into a common table to have disjointness checked.
    """
    if steering_index is not None and heldout_index is not None:
        check_disjoint(steering_index, heldout_index)
    inside = novelty(member, previous, steering_rows, ridge)
    outside = novelty(member, previous, heldout_rows, ridge)
    return {'novelty_in_sample': inside, 'novelty_out_of_sample': outside,
            'novelty_in_over_out': inside / outside if outside > 0 else float('inf')}
