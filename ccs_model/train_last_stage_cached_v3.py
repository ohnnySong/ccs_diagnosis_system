#!/usr/bin/env python3
"""Experiment 3 on cached final-stage inputs to avoid unstable image/CUDA runs."""

from __future__ import annotations
import argparse,json,math,random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from sklearn.metrics import cohen_kappa_score
from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES
from ccs_model.train_opacity_features_v2 import Head

class CachedLastStage(nn.Module):
 def __init__(self,mean,std): super().__init__(); self.stage=convnext_tiny(weights=None).features[7]; self.head=Head(); self.register_buffer('feature_mean',mean); self.register_buffer('feature_std',std)
 def features(self,x):
  f=self.stage(x); mean=F.adaptive_avg_pool2d(f,1).flatten(1); rms=F.adaptive_avg_pool2d(f.square(),1).sqrt().flatten(1); h,w=f.shape[-2:]; center=f[:,:,h//4:max(h//4+1,3*h//4),w//4:max(w//4+1,3*w//4)]; center_mean=F.adaptive_avg_pool2d(center,1).flatten(1); return torch.cat((mean,rms,center_mean),1)
 def forward_features(self,f): return self.head((f-self.feature_mean)/self.feature_std)
 def forward(self,x): return self.forward_features(self.features(x))

def evaluate(model,x,y,device):
 model.eval(); preds=[]
 with torch.no_grad():
  for s in range(0,len(x),32):
   with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'): logits=model(x[s:s+32].to(device).float())
   preds += logits.argmax(1).cpu().tolist()
 m=multiclass_metrics(y.tolist(),preds,OPACITY_NAMES); m['qwk']=float(cohen_kappa_score(y.tolist(),preds,weights='quadratic')); return m

def main():
 p=argparse.ArgumentParser(); p.add_argument('--cache-dir',type=Path,required=True); p.add_argument('--encoder-checkpoint',type=Path,required=True); p.add_argument('--head-checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=8); p.add_argument('--patience',type=int,default=3); p.add_argument('--seed',type=int,default=20260930); p.add_argument('--device',choices=('cpu','cuda'),default='cuda'); args=p.parse_args(); random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed); torch.autograd.set_multithreading_enabled(False); device=torch.device(args.device)
 if device.type=='cpu': torch.set_num_threads(4)
 chunks=[torch.load(f,map_location='cpu',weights_only=False) for f in sorted(args.cache_dir.glob('chunk_*.pt'))]; x=torch.cat([c['stage7_inputs'] for c in chunks]); y=torch.cat([c['labels'] for c in chunks]); splits=sum([c['splits'] for c in chunks],[]); train=torch.tensor([s=='train' for s in splits]); val=torch.tensor([s=='val' for s in splits]); xt,yt=x[train],y[train]; xv,yv=x[val],y[val]
 base=torch.load(args.head_checkpoint,map_location='cpu',weights_only=False); model=CachedLastStage(base['feature_mean'],base['feature_std']); model.head.load_state_dict(base['head_state_dict']); source=torch.load(args.encoder_checkpoint,map_location='cpu',weights_only=False); stage_state={k.removeprefix('encoder.7.'):v for k,v in source['state_dict'].items() if k.startswith('encoder.7.')}; model.stage.load_state_dict(stage_state,strict=True); model.to(device)
 counts=torch.bincount(yt,minlength=4).float(); weights=counts.pow(-.35); weights=(weights/weights.mean()).to(device); optimizer=torch.optim.AdamW([{'params':model.head.parameters(),'lr':5e-5},{'params':model.stage.parameters(),'lr':3e-6}],weight_decay=.08); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); generator=torch.Generator().manual_seed(args.seed); args.output.mkdir(parents=True,exist_ok=False); history=[]; initial=evaluate(model,xv,yv,device); best=.7*initial['exact_accuracy']+.3*initial['qwk']; history.append({'epoch':0,'selection_score':best,'metrics':initial}); torch.save({'architecture':'ccs.opacity-last-stage-cached.v3','state_dict':model.state_dict(),'epoch':0,'metrics':initial},args.output/'checkpoint_best.pt'); stale=0
 for epoch in range(1,args.epochs+1):
  model.train(); order=torch.randperm(len(xt),generator=generator); losses=[]
  for start in range(0,len(order),16):
   idx=order[start:start+16]; inp=xt[idx].to(device).float(); target=yt[idx].to(device); optimizer.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):
    feature=model.features(inp)
    if random.random()<.5 and len(idx)>1:
     perm=torch.randperm(len(idx),device=device); lam=random.uniform(.65,.85); logits=model.forward_features(lam*feature+(1-lam)*feature[perm]); one=F.one_hot(target,4).float(); soft=lam*one+(1-lam)*one[perm]; sample_weight=(soft*weights.unsqueeze(0)).sum(1); loss=(-(soft*F.log_softmax(logits,1)).sum(1)*sample_weight).mean()
    else:
     logits=model.forward_features(feature); ce=F.cross_entropy(logits,target,weight=weights,label_smoothing=.08); levels=torch.arange(4,device=device,dtype=logits.dtype); expected=(logits.softmax(1)*levels).sum(1); loss=ce+.20*F.smooth_l1_loss(expected,target.float(),beta=.75)
   scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach()))
  m=evaluate(model,xv,yv,device); score=.7*m['exact_accuracy']+.3*m['qwk']; record={'epoch':epoch,'train_loss':sum(losses)/len(losses),'selection_score':score,'metrics':m}; history.append(record); print(json.dumps(record),flush=True)
  if score>best: best=score; stale=0; torch.save({'architecture':'ccs.opacity-last-stage-cached.v3','state_dict':model.state_dict(),'epoch':epoch,'metrics':m},args.output/'checkpoint_best.pt')
  else: stale+=1
  if stale>=args.patience: break
 (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n'); (args.output/'run_summary.json').write_text(json.dumps({'status':'complete','best_selection_score':best,'epochs_completed':len(history)-1,'test_accessed':False},indent=2)+'\n')
if __name__=='__main__': main()
