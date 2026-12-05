#!/usr/bin/env python3
"""Frozen-encoder opacity experiment with a cumulative ordinal auxiliary head."""

from __future__ import annotations
import argparse,json,math,random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import cohen_kappa_score
from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES


class OrdinalHead(nn.Module):
    def __init__(self,dropout=.55,hidden=128):
        super().__init__(); self.trunk=nn.Sequential(nn.LayerNorm(2304),nn.Dropout(dropout),nn.Linear(2304,hidden),nn.GELU(),nn.Dropout(dropout)); self.class_head=nn.Linear(hidden,4); self.ordinal_head=nn.Linear(hidden,3)
    def forward(self,x):
        z=self.trunk(x); return self.class_head(z),self.ordinal_head(z)

def ordinal_probability(logits):
    q=torch.sigmoid(logits); q=torch.cummin(q,dim=1).values; p=torch.stack((1-q[:,0],q[:,0]-q[:,1],q[:,1]-q[:,2],q[:,2]),1).clamp_min(1e-7); return p/p.sum(1,keepdim=True)

def fused_probability(class_logits,ordinal_logits): return .70*class_logits.softmax(1)+.30*ordinal_probability(ordinal_logits)

def load(feature_dir):
    chunks=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted(feature_dir.glob('chunk_*.pt'))]; return torch.cat([c['features'] for c in chunks]),torch.cat([c['labels'] for c in chunks]),sum([c['splits'] for c in chunks],[])

def evaluate(model,x,y):
    model.eval()
    with torch.no_grad(): cl,ol=model(x); pred=fused_probability(cl,ol).argmax(1)
    m=multiclass_metrics(y.tolist(),pred.tolist(),OPACITY_NAMES); m['qwk']=float(cohen_kappa_score(y.tolist(),pred.tolist(),weights='quadratic')); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--feature-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=250); p.add_argument('--patience',type=int,default=30); p.add_argument('--seed',type=int,default=20260927); args=p.parse_args(); random.seed(args.seed); torch.manual_seed(args.seed)
    x,y,splits=load(args.feature_dir); train=torch.tensor([s=='train' for s in splits]); val=torch.tensor([s=='val' for s in splits]); xt,yt=x[train],y[train]; xv,yv=x[val],y[val]; mean=xt.mean(0); std=xt.std(0).clamp_min(1e-5); xt=(xt-mean)/std; xv=(xv-mean)/std
    counts=torch.bincount(yt,minlength=4).float(); weights=counts.pow(-.35); weights/=weights.mean(); ordinal_targets=torch.stack([(yt>k).float() for k in range(3)],1); positive=ordinal_targets.sum(0); pos_weight=(len(yt)-positive)/positive.clamp_min(1)
    model=OrdinalHead(); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.10); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=5e-6); generator=torch.Generator().manual_seed(args.seed); args.output.mkdir(parents=True,exist_ok=False); history=[]; best=-math.inf; stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); order=torch.randperm(len(xt),generator=generator); losses=[]
        for start in range(0,len(order),32):
            idx=order[start:start+32]; feat=xt[idx]+.025*torch.randn(xt[idx].shape,generator=generator); target=yt[idx]; ordinal=ordinal_targets[idx]; optimizer.zero_grad(set_to_none=True)
            if random.random()<.5 and len(idx)>1:
                perm=torch.randperm(len(idx),generator=generator); lam=random.uniform(.65,.85); feat=lam*feat+(1-lam)*feat[perm]; class_soft=lam*F.one_hot(target,4).float()+(1-lam)*F.one_hot(target[perm],4).float(); ordinal_soft=lam*ordinal+(1-lam)*ordinal[perm]; cl,ol=model(feat); sample_weight=(class_soft*weights).sum(1); ce=(-(class_soft*F.log_softmax(cl,1)).sum(1)*sample_weight).mean(); coral=F.binary_cross_entropy_with_logits(ol,ordinal_soft,pos_weight=pos_weight)
            else:
                cl,ol=model(feat); ce=F.cross_entropy(cl,target,weight=weights,label_smoothing=.08); coral=F.binary_cross_entropy_with_logits(ol,ordinal,pos_weight=pos_weight)
            loss=ce+.35*coral; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); losses.append(float(loss.detach()))
        scheduler.step(); m=evaluate(model,xv,yv); score=.7*m['macro_f1']+.3*m['balanced_accuracy']; record={'epoch':epoch,'train_loss':sum(losses)/len(losses),'selection_score':score,'metrics':m}; history.append(record)
        if score>best:
            best=score; stale=0; torch.save({'architecture':'ccs.opacity-ordinal.v4','state_dict':model.state_dict(),'feature_mean':mean,'feature_std':std,'epoch':epoch,'metrics':m,'ordinal_weight':.35},args.output/'checkpoint_best.pt')
        else: stale+=1
        if epoch%10==0 or stale==0: print(json.dumps(record),flush=True)
        if stale>=args.patience: break
    (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n'); (args.output/'run_summary.json').write_text(json.dumps({'status':'complete','best_selection_score':best,'epochs_completed':len(history),'test_accessed':False},indent=2)+'\n')
if __name__=='__main__': main()

