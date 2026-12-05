#!/usr/bin/env python3
"""Short-process segments for stable final-stage ConvNeXt fine-tuning."""

from __future__ import annotations
import argparse,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from ccs_model.train_opacity_last_stage_v3 import FineTuneModel
from ccs_model.train_opacity_v2 import SafeOpacityDataset
from ccs_model.train_v4 import _load_rows,_move

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--encoder-checkpoint',type=Path,required=True); p.add_argument('--head-checkpoint',type=Path,required=True); p.add_argument('--state',type=Path,required=True); p.add_argument('--epoch',type=int,required=True); p.add_argument('--start',type=int,required=True); p.add_argument('--end',type=int,required=True); p.add_argument('--seed',type=int,default=20260930); args=p.parse_args(); seed=args.seed+args.epoch*10000+args.start; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.autograd.set_multithreading_enabled(False); device=torch.device('cuda')
 rows=_load_rows(args.manifest,'train'); dataset=SafeOpacityDataset(rows,args.data_root,size=320,train=True); generator=torch.Generator().manual_seed(args.seed+args.epoch); order=torch.randperm(len(rows),generator=generator).tolist(); indices=order[args.start:min(args.end,len(order))]; loader=DataLoader(Subset(dataset,indices),batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
 base=torch.load(args.head_checkpoint,map_location='cpu',weights_only=False); model=FineTuneModel(base['feature_mean'],base['feature_std']); model.head.load_state_dict(base['head_state_dict']); source=torch.load(args.encoder_checkpoint,map_location='cpu',weights_only=False); encoder_state={k.removeprefix('encoder.'):v for k,v in source['state_dict'].items() if k.startswith('encoder.')}; model.encoder.load_state_dict(encoder_state,strict=True); model.to(device); model.encoder.requires_grad_(False); model.encoder[7].requires_grad_(True)
 optimizer=torch.optim.AdamW([{'params':model.head.parameters(),'lr':5e-5},{'params':model.encoder[7].parameters(),'lr':3e-6}],weight_decay=.08)
 if args.state.exists():
  state=torch.load(args.state,map_location='cpu',weights_only=False); model.load_state_dict(state['model_state_dict']); optimizer.load_state_dict(state['optimizer_state_dict'])
 counts=torch.bincount(torch.tensor([int(r['ccs_grade']) for r in rows]),minlength=4).float(); weights=counts.pow(-.35); weights=(weights/weights.mean()).to(device); model.train(); model.encoder.eval(); model.encoder[7].train(); losses=[]
 for raw in loader:
  b=_move(raw,device); optimizer.zero_grad(set_to_none=True)
  with torch.autocast(device_type='cuda',dtype=torch.float16):
   feature=model.features(b['image'])
   if random.random()<.5 and feature.shape[0]>1:
    perm=torch.randperm(feature.shape[0],device=device); lam=random.uniform(.65,.85); logits=model.forward_features(lam*feature+(1-lam)*feature[perm]); one=F.one_hot(b['opacity'],4).float(); soft=lam*one+(1-lam)*one[perm]; sample_weight=(soft*weights.unsqueeze(0)).sum(1); loss=(-(soft*F.log_softmax(logits,1)).sum(1)*sample_weight).mean()
   else:
    logits=model.forward_features(feature); ce=F.cross_entropy(logits,b['opacity'],weight=weights,label_smoothing=.08); levels=torch.arange(4,device=device,dtype=logits.dtype); expected=(logits.softmax(1)*levels).sum(1); loss=ce+.20*F.smooth_l1_loss(expected,b['opacity'].float(),beta=.75)
  loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.head.parameters())+list(model.encoder[7].parameters()),1.); optimizer.step(); losses.append(float(loss.detach()))
 args.state.parent.mkdir(parents=True,exist_ok=True); torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'epoch':args.epoch,'cursor':min(args.end,len(order))},args.state); print({'epoch':args.epoch,'start':args.start,'end':min(args.end,len(order)),'loss':sum(losses)/len(losses)})
if __name__=='__main__': main()

