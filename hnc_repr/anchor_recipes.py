"""Label-free anchor recipes for G4: wider embeddings, SCARF-style contrastive, random floor.

F3's strong anchor (``pretraining.pretrain_strong``: width 256, MLP heads,
unweighted mask loss, early stopping on SSL validation) beats a raw linear
probe on only 2 of 10 tables. This module adds, without touching existing
modules:

* ``vime`` recipes: F3's selected recipe with a different embedding size
  (16, 32, 64, 128). These call ``pretrain_strong`` unchanged.
* ``scarf`` recipes: a SCARF-style contrastive objective (Bahri et al., 2022,
  arXiv:2106.15147). Each row is one view; the other view replaces a random
  60% of its cells with draws from the empirical marginal of the pretraining
  rows (``tabular.corrupt``). A two-layer ReLU projection head (256 units,
  L2-normalised output) feeds an InfoNCE loss with temperature 1, other rows of
  the batch as negatives, batch 128 (the paper's defaults). Training uses the
  same AdamW, warm-up and cosine schedule and early stopping as
  ``pretrain_strong``; the validation loss is InfoNCE on frozen corrupted pairs
  of the SSL validation rows, in fixed batches of 128.
* ``random`` recipes: F3's architecture left at its random initialisation, as
  a floor (untrained features of the same width and embedding).

Every model keeps the ``tabular.TabularEncoder`` forward contract
``forward(x) -> (output, z)``, so ``tabular.functional_model`` and
``core.continuation_step`` work unchanged. For the contrastive encoder,
``output`` is the projection head's normalised output: HNC preserves it on
clean and corrupted rows (``preserved_rows``), which is what InfoNCE reads.

``linear_decodability`` is the label-free score used to choose between recipe
families: the ridge R² of the clean input columns predicted linearly from the
embedding, fitted on pretraining rows and scored on the source hold-out rows.
"""
import copy
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
from torch import nn

from .pretraining import PretrainConfig, _lr_lambda, make_encoder, pretrain_strong, ssl_split
from .tabular import TabularEncoder, corrupt

# F3's selected recipes (results/f3_strong_anchor/stage1/selection.json).
F3_LARGE = dict(steps=10000, width=256, balanced_mask=False, heads='mlp')
F3_SMALL = dict(steps=3000, width=256, balanced_mask=False, heads='mlp')


def f3_config(size_class):
    return dict(F3_SMALL if size_class == 'small' else F3_LARGE)


@dataclass
class ContrastiveConfig:
    """SCARF-style settings; the shared optimiser settings come from ``PretrainConfig``."""
    corruption: float = 0.6
    temperature: float = 1.0
    head_width: int = 256


@dataclass
class AnchorRecipe:
    """One label-free anchor recipe: a family and an embedding size."""
    family: str                     # 'vime', 'scarf' or 'random'
    embedding: int = 16
    contrastive: ContrastiveConfig = field(default_factory=ContrastiveConfig)

    def __post_init__(self):
        if self.family not in ('vime', 'scarf', 'random'):
            raise ValueError("family must be 'vime', 'scarf' or 'random'")

    @property
    def name(self):
        return f'{self.family}_e{self.embedding}'

    @property
    def corruption(self):
        """Corruption rate used for the preserved (and SSL) corrupted rows."""
        return self.contrastive.corruption if self.family == 'scarf' else 0.3

    def to_dict(self):
        return dict(family=self.family, embedding=self.embedding, name=self.name,
                    contrastive=asdict(self.contrastive))

    @classmethod
    def from_dict(cls, d):
        return cls(d['family'], d['embedding'], ContrastiveConfig(**d.get('contrastive', {})))


def stage1_recipes():
    """The G4 stage 1 grid (random floor at the two embedding sizes SCARF uses)."""
    return ([AnchorRecipe('vime', e) for e in (16, 32, 64, 128)]
            + [AnchorRecipe('scarf', e) for e in (16, 64)]
            + [AnchorRecipe('random', e) for e in (16, 64)])


# ------------------------------------------------------------------ contrastive encoder

class ContrastiveEncoder(TabularEncoder):
    """``TabularEncoder`` backbone with a SCARF projection head instead of VIME heads.

    ``forward(x)`` returns ``(normalised head output, z)``. The VIME
    reconstruction and mask heads are removed so every parameter is used.
    """

    def __init__(self, columns, width, embedding, head_width=256):
        super().__init__(columns, width, embedding)
        del self.reconstruction
        del self.mask
        self.head = nn.Sequential(nn.Linear(embedding, head_width), nn.ReLU(),
                                  nn.Linear(head_width, head_width))

    def forward(self, x):
        z = self.backbone(x)
        return nn.functional.normalize(self.head(z), dim=1), z


def info_nce(h_clean, h_corrupt, temperature=1.0):
    """InfoNCE with the corrupted view of the same row as positive, other rows as negatives."""
    logits = h_clean @ h_corrupt.T / temperature
    return nn.functional.cross_entropy(logits, torch.arange(len(h_clean)))


@torch.no_grad()
def contrastive_metrics(model, x, xc, temperature=1.0, batch=128):
    """InfoNCE, positive-pair cosine and top-1 retrieval accuracy on fixed pairs, in fixed batches.

    Rows are taken in order, in chunks of ``batch``; a trailing chunk smaller
    than 2 rows is dropped. Batch size is fixed so values are comparable
    across models trained with the same ``batch``.
    """
    model.eval()
    losses, weights, cos, hits = [], [], [], []
    for s in range(0, len(x), batch):
        a, b = x[s:s + batch], xc[s:s + batch]
        if len(a) < 2:
            continue
        ha, hb = model(a)[0], model(b)[0]
        losses.append(float(info_nce(ha, hb, temperature)))
        weights.append(len(a))
        cos.append((ha * hb).sum(1))
        hits.append(((ha @ hb.T).argmax(1) == torch.arange(len(a))).float())
    w = np.asarray(weights, dtype=float)
    return {'loss': float(np.dot(losses, w) / w.sum()),
            'positive_cosine': float(torch.cat(cos).mean()),
            'retrieval_top1': float(torch.cat(hits).mean())}


@torch.enable_grad()
def pretrain_contrastive(pool, cfg=None, contrastive=None, **overrides):
    """SCARF-style pretraining on ``pool``; returns ``(model, log)`` like ``pretrain_strong``.

    Uses ``cfg.width``, ``cfg.embedding``, ``cfg.steps``, ``cfg.lr``,
    ``cfg.final_lr``, ``cfg.warmup``, ``cfg.weight_decay``, ``cfg.batch``,
    ``cfg.val_fraction``, ``cfg.patience``, ``cfg.min_delta`` and ``cfg.seed``;
    ``cfg.corruption``, ``cfg.heads``, ``cfg.depth`` and ``cfg.balanced_mask``
    are ignored (the corruption rate comes from ``contrastive``). The best
    validation state is restored.
    """
    cfg = PretrainConfig(**{**asdict(cfg or PretrainConfig()), **overrides})
    con = contrastive or ContrastiveConfig()
    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    tr_idx, va_idx = ssl_split(len(pool), cfg.val_fraction, cfg.seed)
    train = pool[torch.as_tensor(tr_idx)]
    model = ContrastiveEncoder(pool.shape[1], cfg.width, cfg.embedding, con.head_width)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    validate = len(va_idx) > 0
    if validate:
        val = pool[torch.as_tensor(va_idx)]
        vgen = torch.Generator().manual_seed(cfg.seed + 977)
        vx = torch.cat([val, val])
        vxc, _ = corrupt(vx, train, con.corruption, vgen)
    every = cfg.resolved_eval_every()
    best, best_state, best_step, bad, history = float('inf'), None, 0, 0, []
    step = 0
    for step in range(1, cfg.steps + 1):
        model.train()
        x = train[torch.randint(len(train), (min(cfg.batch, len(train)),), generator=gen)]
        xc, _ = corrupt(x, train, con.corruption, gen)
        loss = info_nce(model(x)[0], model(xc)[0], con.temperature)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if validate and (step % every == 0 or step == cfg.steps):
            m = contrastive_metrics(model, vx, vxc, con.temperature, cfg.batch)
            history.append({'step': step, 'loss': m['loss']})
            if m['loss'] < best * (1 - cfg.min_delta):
                best, best_step, bad = m['loss'], step, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_step = step
    model.eval()
    log = {'config': asdict(cfg), 'contrastive': asdict(con), 'ssl_train_rows': len(tr_idx),
           'ssl_val_rows': len(va_idx), 'best_step': best_step, 'last_step': step,
           'stopped_early': step < cfg.steps, 'history': history,
           'wall_time': time.perf_counter() - start,
           'val': contrastive_metrics(model, vx, vxc, con.temperature, cfg.batch) if validate else None}
    return model, log


def random_encoder(columns, width, embedding, seed):
    """F3's architecture (MLP heads) at its seeded random initialisation."""
    torch.manual_seed(seed)
    return make_encoder(columns, width, embedding, 2, 'mlp').eval()


def build_anchor(pool, recipe, size_class, seed, embedding=None):
    """Pretrain (or initialise) one anchor of ``recipe`` on ``pool``; returns ``(model, log)``.

    ``size_class`` picks F3's step budget (10,000 large, 3,000 small).
    ``embedding`` overrides the recipe's embedding size (for wide controls).
    """
    base = PretrainConfig(seed=seed, embedding=embedding or recipe.embedding,
                          **f3_config(size_class))
    if recipe.family == 'vime':
        model, log = pretrain_strong(pool, base)
    elif recipe.family == 'scarf':
        model, log = pretrain_contrastive(pool, base, recipe.contrastive)
    else:
        start = time.perf_counter()
        model = random_encoder(pool.shape[1], base.width, base.embedding, seed)
        log = {'config': asdict(base), 'best_step': 0, 'last_step': 0, 'history': [],
               'wall_time': time.perf_counter() - start, 'val': None}
    log['recipe'] = recipe.to_dict()
    return model, log


def preserved_rows(rows, pool, recipe, generator):
    """Rows whose outputs HNC preserves: clean rows and one frozen corrupted copy.

    For VIME the outputs are reconstruction and mask logits; for SCARF they are
    the normalised projections that InfoNCE compares. The corruption rate is
    the recipe's own (0.3 for VIME, 0.6 for SCARF).
    """
    corrupted, _ = corrupt(rows, pool, recipe.corruption, generator)
    return torch.cat([rows, corrupted])


def linear_decodability(z_fit, x_fit, z_eval, x_eval, alpha=1.0):
    """Label-free: R² (averaged over columns) of ``x_eval`` predicted by ridge from ``z_eval``.

    The ridge map and the embedding standardisation are fitted on
    ``(z_fit, x_fit)`` only. Columns with zero variance on the fit rows are skipped.
    """
    z_fit, z_eval = np.asarray(z_fit, float), np.asarray(z_eval, float)
    x_fit, x_eval = np.asarray(x_fit, float), np.asarray(x_eval, float)
    mu, sd = z_fit.mean(0), z_fit.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    a, b = (z_fit - mu) / sd, (z_eval - mu) / sd
    a = np.hstack([a, np.ones((len(a), 1))])
    b = np.hstack([b, np.ones((len(b), 1))])
    reg = alpha * np.eye(a.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(a.T @ a + reg, a.T @ x_fit)
    pred = b @ w
    keep = x_fit.std(0) > 1e-8
    resid = ((x_eval - pred) ** 2).sum(0)
    total = ((x_eval - x_eval.mean(0)) ** 2).sum(0)
    ok = keep & (total > 0)
    return float(np.mean(1 - resid[ok] / total[ok]))


def with_embedding(recipe, embedding):
    return replace(recipe, embedding=embedding)
