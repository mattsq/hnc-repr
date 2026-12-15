"""Synthetic task with a source nuisance factor useful for a downstream task."""
import argparse
import json
import torch
from torch import nn
from torch.func import functional_call
from .core import continuation_step
from .objectives import linear_cka, residual_novelty, logdet_gain
from .probes import probe

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 8))
        self.head = nn.Linear(8, 2)
    def forward(self, x):
        z = self.backbone(x)
        return self.head(z), z


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--members', type=int, default=2)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--objective', choices=['cka','residual','logdet','random'], default='residual')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    def sample(n):
        x = torch.randn(n,8)
        return x, (x[:,0]+x[:,1]>0).long(), (x[:,2]*x[:,3]+x[:,4]>0).long()
    source, ys, _ = sample(2048)
    model = Encoder()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(200):
        opt.zero_grad(); loss = nn.functional.cross_entropy(model(source)[0],ys); loss.backward(); opt.step()
    model.eval()
    shapes = [(n,p.shape,p.numel()) for n,p in model.named_parameters()]
    theta0 = torch.cat([p.detach().flatten() for p in model.parameters()])
    def run(t,x):
        params = {}; offset=0
        for n,s,k in shapes:
            params[n]=t[offset:offset+k].reshape(s); offset+=k
        return functional_call(model, params, (x,))
    steering,_,_ = sample(256)
    hold,_,_ = sample(512)
    tr,_,ytr = sample(100)
    te,_,yte = sample(1000)
    teacher = run(theta0,steering)[0].detach()
    members=[theta0]
    logs=[]
    for i in range(args.members):
        existing = torch.cat([run(t,steering)[1] for t in members],dim=1).detach()
        def objective(t):
            z = run(t,steering)[1]
            if args.objective=='cka':
                return -torch.stack([linear_cka(z,run(m,steering)[1].detach()) for m in members]).mean()
            if args.objective=='logdet': return logdet_gain(z, existing)
            return residual_novelty(z,existing)
        t=theta0.clone()
        # Random initial direction avoids zero gradients at exact equality.
        for step in range(args.steps):
            t, info = continuation_step(t, lambda v: run(v,steering)[0],teacher,
                None if step==0 or args.objective=='random' else objective,
                step_size=.15, damping=.001, cg_steps=15, tolerance=1e-4)
            logs.append({'member':i,'step':step,**info})
        members.append(t)
    with torch.no_grad():
        zs=[run(t,tr)[1].numpy() for t in members]; zt=[run(t,te)[1].numpy() for t in members]
        teacher_hold=run(theta0,hold)[0]
        agreement=[float((run(t,hold)[0].argmax(1)==teacher_hold.argmax(1)).float().mean()) for t in members]
        report={'seed':args.seed,'objective':args.objective,'heldout_agreement':agreement,
            'anchor_accuracy':probe(zs[:1],zt[:1],ytr.numpy(),yte.numpy()),
            'ensemble_accuracy':probe(zs,zt,ytr.numpy(),yte.numpy()),
            'dimension_matched_accuracy':probe(zs,zt,ytr.numpy(),yte.numpy(),dimension=8),
            'accepted_steps':sum(l['accepted'] for l in logs),'steps':logs}
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
