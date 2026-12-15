"""Pilot: torchvision ImageNet-pretrained ViT-B/16, CIFAR-100 transfer.
Requires downloads and substantial compute. By default only the last block,
final norm, and classifier are mutable. Not a reproduction of paper's ViT-S.
"""
import argparse
import json
from pathlib import Path
import torch
from torch.func import functional_call
from torchvision import datasets, models
from .core import continuation_step
from .objectives import linear_cka, residual_novelty, logdet_gain
from .probes import probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='data')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--members', type=int, default=2)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--cg-steps', type=int, default=10)
    p.add_argument('--steering-size', type=int, default=32)
    p.add_argument('--labels-per-class', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--objective', choices=['cka','residual','logdet','random'], default='cka')
    p.add_argument('--damping', type=float, default=1e-4)
    p.add_argument('--step-size', type=float, default=.1)
    p.add_argument('--tolerance', type=float, default=1e-4)
    p.add_argument('--out', default='runs/vision.json')
    args=p.parse_args()
    torch.manual_seed(args.seed)
    rng=torch.Generator().manual_seed(args.seed)
    weights=models.ViT_B_16_Weights.DEFAULT
    model=models.vit_b_16(weights=weights).eval().to(args.device)
    # Functional wrapper exposes the penultimate representation without hooks.
    class Encoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m=m
        def forward(self,x):
            x=self.m._process_input(x)
            x=torch.cat([self.m.class_token.expand(x.shape[0],-1,-1),x],dim=1)
            z=self.m.encoder(x)[:,0]
            return self.m.heads(z),z
    enc=Encoder(model)
    prefix=f'm.encoder.layers.encoder_layer_{len(model.encoder.layers)-1}.'
    params=[(n,v) for n,v in enc.named_parameters() if n.startswith((prefix,'m.encoder.ln.','m.heads.'))]
    theta0=torch.cat([v.detach().flatten() for _,v in params]); del model
    def run(t,x):
        d={}; off=0
        for n,v in params:
            d[n]=t[off:off+v.numel()].view_as(v); off+=v.numel()
        return functional_call(enc,d,(x,))
    train=datasets.CIFAR100(args.root,train=True,download=True,transform=weights.transforms())
    test=datasets.CIFAR100(args.root,train=False,download=True,transform=weights.transforms())
    order=torch.randperm(len(train),generator=rng).tolist()
    steer_idx=order[:args.steering_size]; hold_idx=order[args.steering_size:2*args.steering_size]
    used=set(steer_idx+hold_idx); counts=[0]*100; labelled=[]
    for i in order:
        if i in used: continue
        y=train.targets[i]
        if counts[y]<args.labels_per_class:
            labelled.append(i); counts[y]+=1
    steer=torch.stack([train[i][0] for i in steer_idx]).to(args.device)
    hold=torch.stack([train[i][0] for i in hold_idx]).to(args.device)
    with torch.no_grad(): teacher=run(theta0,steer)[0]; held=run(theta0,hold)[0]
    members=[theta0]; logs=[]
    for m in range(args.members):
        with torch.no_grad(): old=[run(t,steer)[1] for t in members]
        existing=torch.cat(old,dim=1)
        def objective(t):
            z=run(t,steer)[1]
            if args.objective=='cka': return -torch.stack([linear_cka(z,f) for f in old]).mean()
            if args.objective=='logdet': return logdet_gain(z,existing)
            return residual_novelty(z,existing)
        t=theta0.clone()
        for step in range(args.steps):
            t,info=continuation_step(t,lambda t:run(t,steer)[0],teacher,
                None if step==0 or args.objective=='random' else objective,
                damping=args.damping,step_size=args.step_size,cg_steps=args.cg_steps,tolerance=args.tolerance)
            logs.append({'member':m,'step':step,**info}); print(logs[-1],flush=True)
        members.append(t)
    def extract(t,ds,ids):
        loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,ids),batch_size=args.batch_size,shuffle=False)
        with torch.no_grad(): return torch.cat([run(t,x.to(args.device))[1].cpu() for x,_ in loader]).numpy()
    train_z=[extract(t,train,labelled) for t in members]
    test_z=[extract(t,test,list(range(len(test)))) for t in members]
    ytr=[train.targets[i] for i in labelled]; yte=test.targets
    with torch.no_grad():
        agreement=[float((run(t,hold)[0].argmax(1)==held.argmax(1)).float().mean()) for t in members]
        drift=[float((run(t,hold)[0]-held).square().mean()/2) for t in members]
    report={'config':vars(args),'heldout_agreement':agreement,'heldout_drift':drift,'steps':logs,
            'anchor_accuracy':probe(train_z[:1],test_z[:1],ytr,yte),
            'ensemble_accuracy':probe(train_z,test_z,ytr,yte),
            'dimension_matched_accuracy':probe(train_z,test_z,ytr,yte,dimension=train_z[0].shape[1])}
    path=Path(args.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2))
    torch.save({'params':[n for n,_ in params],'deltas':[ (t-theta0).cpu() for t in members[1:]],'config':vars(args)},path.with_suffix('.pt'))
    print({k:v for k,v in report.items() if k not in ('steps','config')})

if __name__=='__main__': main()
