"""Inductive numeric-table pilot: VIME-inspired corruption, HNC, frozen probes.

No downstream labels enter pretraining or continuation. A new anchor is trained
per table. This is not cross-table foundation-model pretraining.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import LabelEncoder
from .core import continuation_step
from .objectives import linear_cka, residual_novelty, logdet_gain
from .probes import probe


class TabularEncoder(nn.Module):
    def __init__(self, columns, width, embedding):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(columns, width), nn.GELU(),
                                      nn.Linear(width, width), nn.GELU(),
                                      nn.Linear(width, embedding))
        self.reconstruction = nn.Linear(embedding, columns)
        self.mask = nn.Linear(embedding, columns)

    def forward(self, x):
        z = self.backbone(x)
        return torch.cat([self.reconstruction(z), self.mask(z)], dim=1), z


def corrupt(x, pool, probability, generator):
    """Independently replace selected cells with training marginal draws."""
    mask = torch.rand(x.shape, generator=generator) < probability
    indices = torch.randint(len(pool), x.shape, generator=generator)
    draws = pool[indices, torch.arange(x.shape[1])]
    return torch.where(mask, draws, x), mask


def load_data(dataset, path, target, seed):
    if dataset == 'synthetic':
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(4000, 20))
        x[:, 8:] += 0.6 * x[:, :4][:, np.arange(12) % 4]
        y = (x[:, 0] * x[:, 1] + np.sin(x[:, 2]) + .3*x[:, 3] > 0).astype(int)
        return x, y
    if dataset == 'breast-cancer':
        return load_breast_cancer(return_X_y=True)
    if not path or not target:
        raise ValueError('--csv and --target are required for dataset=csv')
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if target not in (reader.fieldnames or []):
            raise ValueError('Target column not found')
        cols = [k for k in reader.fieldnames if k != target]
        rows = [r for r in reader if r[target].strip()]
    x = np.array([[float(r[k]) if r[k].strip().lower() not in ('', 'na', 'nan', 'null') else np.nan
                   for k in cols] for r in rows], dtype=float)
    return x, LabelEncoder().fit_transform([r[target] for r in rows])


def split_indices(n, seed):
    # Test rows and probe labels never enter construction or preprocessing.
    p = np.random.default_rng(seed).permutation(n)
    a,b,c,d = (int(n*f) for f in (.4,.6,.7,.85))
    return p[:a], p[a:b], p[b:c], p[c:d], p[d:]


def preprocess(x, train_idx):
    x = np.where(np.isfinite(x), x, np.nan)
    # All-missing columns in pretraining are dropped, not learned from held-out data.
    keep = np.isfinite(x[train_idx]).any(axis=0)
    if not keep.any():
        raise ValueError('No observed numeric columns in pretraining partition')
    x = x[:, keep]
    median = np.nanmedian(x[train_idx], axis=0)
    missing = ~np.isfinite(x)
    x = np.where(missing, median, x)
    mu, sd = x[train_idx].mean(0), x[train_idx].std(0)
    x = (x-mu)/np.where(sd>1e-8, sd, 1.)
    # Include indicators only for columns missing in pretraining.
    indicators = missing[:, missing[train_idx].any(0)]
    return torch.tensor(np.concatenate([x, indicators], axis=1), dtype=torch.float32)


@torch.enable_grad()
def pretrain(pool, width, embedding, steps, seed, probability):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TabularEncoder(pool.shape[1], width, embedding)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x = pool[torch.randint(len(pool), (min(128,len(pool)),), generator=gen)]
        xc, mask = corrupt(x, pool, probability, gen)
        output, _ = model(xc)
        recon, logits = output.chunk(2, dim=1)
        # VIME-inspired, not the original VIME training recipe.
        loss = nn.functional.mse_loss(recon,x) + nn.functional.binary_cross_entropy_with_logits(logits,mask.float())
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def functional_model(model):
    specs = [(n,p.shape,p.numel()) for n,p in model.named_parameters()]
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])
    def run(t, x):
        params = {}; offset=0
        for name,shape,n in specs:
            params[name] = t[offset:offset+n].reshape(shape); offset += n
        return functional_call(model,params,(x,))
    return theta, run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['synthetic','breast-cancer','csv'], default='synthetic')
    p.add_argument('--csv'); p.add_argument('--target'); p.add_argument('--out')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--members', type=int, default=2, help='Additional encoders, excluding anchor')
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--pretrain-steps', type=int, default=300)
    p.add_argument('--width', type=int, default=64); p.add_argument('--embedding', type=int, default=16)
    p.add_argument('--steering-size', type=int, default=256); p.add_argument('--cg-steps', type=int, default=12)
    p.add_argument('--damping', type=float, default=1e-3); p.add_argument('--step-size', type=float, default=.1)
    p.add_argument('--tolerance', type=float, default=1e-4); p.add_argument('--corruption', type=float, default=.3)
    p.add_argument('--probe-c', type=float, default=1.)
    p.add_argument('--objective', choices=['cka','residual','logdet','random'], default='residual')
    p.add_argument('--no-independent', action='store_true')
    args=p.parse_args()
    if args.members<1 or args.steps<1 or args.pretrain_steps<1 or args.steering_size<2 or not 0<args.corruption<1:
        p.error('Positive members/steps/pretrain-steps and steering-size >=2; corruption in (0,1) required')
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(args.seed+42)
    raw,y=load_data(args.dataset,args.csv,args.target,args.seed)
    parts=split_indices(len(raw),args.seed)
    if min(map(len,parts))<2: raise ValueError('Table too small')
    x=preprocess(raw,parts[0]); pool,steer,hold,tr,te=[x[idx] for idx in parts]
    ytr,yte=y[parts[3]],y[parts[4]]
    if len(np.unique(ytr))<2 or not set(yte).issubset(set(ytr)):
        raise ValueError('Probe training partition lacks classes; try a larger table or another seed')
    steer=steer[:args.steering_size]
    # Freeze corruption draws during continuation so curvature and objectives are deterministic.
    sc,_=corrupt(steer,pool,args.corruption,gen); hc,hm=corrupt(hold,pool,args.corruption,gen)
    sx=torch.cat([steer,sc]); hx=torch.cat([hold,hc])
    anchor=pretrain(pool,args.width,args.embedding,args.pretrain_steps,args.seed,args.corruption)
    t0,run=functional_model(anchor)
    teacher=run(t0,sx)[0].detach(); hold_teacher=run(t0,hx)[0].detach()
    members=[t0]; logs=[]
    for i in range(args.members):
        blocks=[run(t,steer)[1].detach() for t in members]; existing=torch.cat(blocks,dim=1)
        def objective(t):
            z=run(t,steer)[1]
            if args.objective=='cka': return -torch.stack([linear_cka(z,b) for b in blocks]).mean()
            if args.objective=='logdet': return logdet_gain(z,existing)
            return residual_novelty(z,existing)
        t=t0.clone()
        for s in range(args.steps):
            t,info=continuation_step(t,lambda v:run(v,sx)[0],teacher,
                None if s==0 or args.objective=='random' else objective,
                damping=args.damping,step_size=args.step_size,cg_steps=args.cg_steps,
                tolerance=args.tolerance,generator=gen)
            logs.append(dict(member=i+1,step=s,**info))
        members.append(t)
    def evaluate(zs,zt,dimension=None):
        return probe(zs,zt,ytr,yte,c=args.probe_c,dimension=dimension,seed=args.seed)
    with torch.no_grad():
        zs=[run(t,tr)[1].numpy() for t in members]; zt=[run(t,te)[1].numpy() for t in members]
        report={'config':vars(args),'split_sizes':dict(zip(['pretrain','steer','source_holdout','probe_train','probe_test'],map(len,parts))),
            'steering_rows':len(steer),'feature_dimension':args.embedding,'raw_linear_accuracy':evaluate([tr.numpy()],[te.numpy()]),
            'anchor_accuracy':evaluate(zs[:1],zt[:1]),'ensemble_accuracy':evaluate(zs,zt),
            'dimension_matched_accuracy':evaluate(zs,zt,args.embedding),
            'prefix_accuracies':[evaluate(zs[:i],zt[:i]) for i in range(1,len(zs)+1)],
            'member_metrics':[], 'steps':logs}
        for t in members:
            pred=run(t,hx)[0]; r,m=pred[len(hold):].chunk(2,dim=1)
            report['member_metrics'].append({'heldout_teacher_mse':float((pred-hold_teacher).square().mean()),
                'heldout_reconstruction_mse':float((r-hold).square().mean()),
                'heldout_mask_accuracy':float(((m>0)==hm).float().mean()),
                'relative_weight_distance':float((t-t0).norm()/t0.norm())})
        if not args.no_independent:
            izs=[zs[0]]; izt=[zt[0]]
            for i in range(args.members):
                model=pretrain(pool,args.width,args.embedding,args.pretrain_steps,args.seed+i+100,args.corruption)
                izs.append(model(tr)[1].numpy()); izt.append(model(te)[1].numpy())
            report['independent_ensemble_accuracy']=evaluate(izs,izt)
            report['independent_dimension_matched_accuracy']=evaluate(izs,izt,args.embedding)
    if args.out:
        out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(report,indent=2))
        torch.save({'anchor':anchor.state_dict(),'deltas':[t-t0 for t in members[1:]],'config':vars(args),
                    'splits':[torch.tensor(a) for a in parts]},out.with_suffix('.pt'))
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
