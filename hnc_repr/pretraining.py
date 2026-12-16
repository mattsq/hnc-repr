"""Longer, validated SSL pretraining for the tabular anchor (round 2, F3).

``tabular.pretrain`` trains the VIME-style encoder for a fixed 300 AdamW steps
at a constant learning rate, with no validation. Round 1 found that anchor weak:
its mask head sits at the majority-class rate and a raw linear probe beats it
on 6 of 8 benchmark tables. This module adds, without touching ``tabular.py``:

* a learning-rate schedule (linear warm-up, then cosine decay to ``final_lr``),
* early stopping on an SSL validation split carved from the pretraining
  partition only (no downstream labels, no steering, hold-out or probe rows),
  restoring the best validation state,
* an optional class-balanced mask loss (``pos_weight = (1 - p) / p`` for
  corruption probability ``p``), so the mask head cannot win by predicting
  "not corrupted" everywhere,
* a wider or deeper encoder option, and optional one-hidden-layer heads.

Round 3 (G3) adds, backward-compatibly: ``ENCODER_SIZES`` presets for larger
encoders, and ``PretrainConfig.max_seconds``, a wall-clock budget after which
training stops (after one last validation check), so a longer-trained or wider
anchor can be held to the same compute as a bank. The default (0) means no
limit, so every existing recipe and F3 result is unchanged.

Models are ``tabular.TabularEncoder`` instances (or a subclass with a deeper
backbone and the same ``forward`` contract), so ``tabular.functional_model``,
``core.continuation_step`` and every existing evaluation work unchanged.
"""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from .tabular import TabularEncoder, corrupt


@dataclass
class PretrainConfig:
    steps: int = 3000            # maximum optimiser steps
    width: int = 64
    embedding: int = 16
    depth: int = 2               # hidden layers in the backbone (2 = TabularEncoder)
    heads: str = 'linear'        # 'linear' (as TabularEncoder) or 'mlp' (one GELU layer of ``width``)
    lr: float = 1e-3
    final_lr: float = 1e-5       # end of the cosine decay
    warmup: float = 0.05         # fraction of ``steps`` spent warming up
    weight_decay: float = 1e-2   # AdamW default, as in tabular.pretrain
    batch: int = 128
    corruption: float = 0.3
    balanced_mask: bool = False  # class-balanced mask BCE
    val_fraction: float = 0.15   # carved from the pretraining partition
    eval_every: int = 0          # 0: max(25, steps // 60)
    patience: int = 10           # evaluations without improvement before stopping
    min_delta: float = 1e-4      # relative improvement that counts
    seed: int = 0
    max_seconds: float = 0.0     # wall-clock budget; 0 = no limit (G3)

    def resolved_eval_every(self):
        return self.eval_every or max(25, self.steps // 60)


class DeepTabularEncoder(TabularEncoder):
    """``TabularEncoder`` with ``depth`` hidden GELU layers instead of two."""

    def __init__(self, columns, width, embedding, depth):
        super().__init__(columns, width, embedding)
        layers = [nn.Linear(columns, width), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.GELU()]
        self.backbone = nn.Sequential(*layers, nn.Linear(width, embedding))


def make_encoder(columns, width, embedding, depth=2, heads='linear'):
    """A ``TabularEncoder`` (or subclass) with the requested backbone depth and heads.

    ``heads='mlp'`` replaces the linear reconstruction and mask heads with one
    hidden GELU layer of ``width`` units each. The embedding ``z`` (the probed
    representation) keeps its size, so probes stay comparable; the heads only
    stop the 16-dimensional bottleneck from having to be linearly decodable
    into both targets at once.
    """
    if depth < 1:
        raise ValueError('depth must be at least 1')
    if heads not in ('linear', 'mlp'):
        raise ValueError("heads must be 'linear' or 'mlp'")
    model = (TabularEncoder(columns, width, embedding) if depth == 2
             else DeepTabularEncoder(columns, width, embedding, depth))
    if heads == 'mlp':
        model.reconstruction = nn.Sequential(nn.Linear(embedding, width), nn.GELU(),
                                             nn.Linear(width, columns))
        model.mask = nn.Sequential(nn.Linear(embedding, width), nn.GELU(), nn.Linear(width, columns))
    return model


# Encoder presets (width, depth, embedding) for the G3 size sweep. 'base' is the
# F3 large-table anchor (width 256, two hidden layers, embedding 16).
ENCODER_SIZES = {
    'base': dict(width=256, depth=2, embedding=16),
    'medium': dict(width=512, depth=3, embedding=32),
    'large': dict(width=1024, depth=4, embedding=32),
}


def ssl_split(n, fraction, seed):
    """Split pretraining-partition row positions into SSL train and SSL validation.

    At least 8 rows go to each side when ``n >= 16``; with fewer rows the
    validation side is empty and early stopping is disabled.
    """
    perm = np.random.default_rng(seed + 31337).permutation(n)
    if n < 16 or fraction <= 0:
        return perm, perm[:0]
    k = int(np.clip(round(n * fraction), 8, n - 8))
    return np.sort(perm[k:]), np.sort(perm[:k])


def mask_pos_weight(probability, balanced):
    return torch.tensor((1 - probability) / probability) if balanced else None


def ssl_loss(model, x, xc, mask, pos_weight=None):
    output, _ = model(xc)
    recon, logits = output.chunk(2, dim=1)
    rec = nn.functional.mse_loss(recon, x)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, mask.float(), pos_weight=pos_weight)
    return rec + bce, rec, bce


@torch.no_grad()
def ssl_metrics(model, x, xc, mask, pos_weight=None):
    """Validation SSL metrics on fixed corrupted rows.

    ``loss`` is the model's own training objective; ``reconstruction_mse`` and
    ``mask_bce`` (unweighted) are comparable across mask weightings. Mask
    accuracy thresholds logits at 0; ``mask_majority`` is the accuracy of
    always predicting "not corrupted"; ``mask_auroc`` is threshold-free.
    """
    model.eval()
    loss, rec, _ = ssl_loss(model, x, xc, mask, pos_weight)
    output, _ = model(xc)
    logits = output.chunk(2, dim=1)[1]
    m = mask.float()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, m)
    pred = logits > 0
    pos = mask.sum().item()
    out = {'loss': float(loss), 'reconstruction_mse': float(rec), 'mask_bce': float(bce),
           'mask_accuracy': float((pred == mask).float().mean()),
           'mask_majority': float(1 - m.mean()),
           'mask_balanced_accuracy': float('nan'), 'mask_auroc': float('nan'),
           'corrupted_cell_mse': float((output.chunk(2, dim=1)[0] - x)[mask].square().mean())
           if pos else float('nan')}
    if 0 < pos < mask.numel():
        tpr = (pred & mask).sum().item() / pos
        tnr = (~pred & ~mask).sum().item() / (mask.numel() - pos)
        out['mask_balanced_accuracy'] = (tpr + tnr) / 2
        out['mask_auroc'] = float(roc_auc_score(mask.flatten().numpy(), logits.flatten().numpy()))
    return out


def _lr_lambda(cfg):
    warm = max(1, int(cfg.warmup * cfg.steps))
    floor = cfg.final_lr / cfg.lr

    def f(step):
        if step < warm:
            return (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, cfg.steps - warm))
        return floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress))
    return f


@torch.enable_grad()
def pretrain_strong(pool, cfg=None, **overrides):
    """Pretrain an anchor on ``pool`` (the pretraining partition) and return ``(model, log)``.

    The SSL validation rows are a seeded subset of ``pool``; corruption draws
    for both sides come from the SSL training rows only, and the validation
    corruption is frozen so every evaluation sees the same inputs. The returned
    model holds the parameters with the best validation ``loss`` and is in eval
    mode. ``log`` has the config, the best and last step, the validation
    history, final validation metrics and wall time.
    """
    cfg = PretrainConfig(**{**asdict(cfg or PretrainConfig()), **overrides})
    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    tr_idx, va_idx = ssl_split(len(pool), cfg.val_fraction, cfg.seed)
    train = pool[torch.as_tensor(tr_idx)]
    model = make_encoder(pool.shape[1], cfg.width, cfg.embedding, cfg.depth, cfg.heads)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    pos_weight = mask_pos_weight(cfg.corruption, cfg.balanced_mask)
    validate = len(va_idx) > 0
    if validate:
        val = pool[torch.as_tensor(va_idx)]
        vgen = torch.Generator().manual_seed(cfg.seed + 977)
        # Two frozen corruption draws per validation row reduce evaluation noise.
        vx = torch.cat([val, val])
        vxc, vmask = corrupt(vx, train, cfg.corruption, vgen)
    every = cfg.resolved_eval_every()
    best, best_state, best_step, bad, history = float('inf'), None, 0, 0, []
    step = 0
    for step in range(1, cfg.steps + 1):
        model.train()
        x = train[torch.randint(len(train), (min(cfg.batch, len(train)),), generator=gen)]
        xc, mask = corrupt(x, train, cfg.corruption, gen)
        loss = ssl_loss(model, x, xc, mask, pos_weight)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        out_of_time = cfg.max_seconds > 0 and time.perf_counter() - start >= cfg.max_seconds
        if validate and (step % every == 0 or step == cfg.steps or out_of_time):
            m = ssl_metrics(model, vx, vxc, vmask, pos_weight)
            history.append({'step': step, 'loss': m['loss'],
                            'reconstruction_mse': m['reconstruction_mse']})
            if m['loss'] < best * (1 - cfg.min_delta):
                best, best_step, bad = m['loss'], step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if out_of_time:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_step = step
    stopped_at_budget = cfg.max_seconds > 0 and time.perf_counter() - start >= cfg.max_seconds \
        and step < cfg.steps
    model.eval()
    log = {'config': asdict(cfg), 'ssl_train_rows': len(tr_idx), 'ssl_val_rows': len(va_idx),
           'best_step': best_step, 'last_step': step, 'stopped_early': step < cfg.steps,
           'stopped_at_budget': bool(stopped_at_budget),
           'history': history, 'wall_time': time.perf_counter() - start,
           'val': ssl_metrics(model, vx, vxc, vmask, pos_weight) if validate else None}
    return model, log
