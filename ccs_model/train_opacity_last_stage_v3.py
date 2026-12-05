#!/usr/bin/env python3
"""Experiment 3: unfreeze only the final ConvNeXt stage for opacity grading."""

from __future__ import annotations
import argparse,json,math,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from sklearn.metrics import cohen_kappa_score
from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES
from ccs_model.train_opacity_features_v2 import Head
from ccs_model.train_opacity_v2 import SafeOpacityDataset
from ccs_model.train_v4 import _load_rows,_loader,_move


class FineTuneModel(nn.Module):
    def __init__(self,mean,std):
        super().__init__(); self.encoder=convnext_tiny(weights=None).features; self.head=Head(); self.register_buffer('feature_mean',mean); self.register_buffer('feature_std',std)
    def features(self,image):
        f=self.encoder(image); mean=F.adaptive_avg_pool2d(f,1).flatten(1); rms=F.adaptive_avg_pool2d(f.square(),1).sqrt().flatten(1); h,w=f.shape[-2:]; center=f[:,:,h//4:max(h//4+1,3*h//4),w//4:max(w//4+1,3*w//4)]; center_mean=F.adaptive_avg_pool2d(center,1).flatten(1); return torch.cat((mean,rms,center_mean),1)
    def forward_features(self,feature): return self.head((feature-self.feature_mean)/self.feature_std)
    def forward(self,image): return self.forward_features(self.features(image))

def evaluate(model,loader,device):
    model.eval(); ref=[]; pred=[]
    with torch.no_grad():
        for raw in loader:
            b=_move(raw,device)
            with torch.autocast(device_type='cuda',dtype=torch.float16): logits=model(b['image'])
            ref += [int(x) for x in b['opacity'].cpu()]; pred += [int(x) for x in logits.argmax(1).cpu()]
    m=multiclass_metrics(ref,pred,OPACITY_NAMES); m['qwk']=float(cohen_kappa_score(ref,pred,weights='quadratic')); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--encoder-checkpoint',type=Path,required=True); p.add_argument('--head-checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=8); p.add_argument('--frozen-epochs',type=int,default=2); p.add_argument('--seed',type=int,default=20260930); args=p.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed); torch.autograd.set_multithreading_enabled(False); device=torch.device('cuda')
    train_rows=_load_rows(args.manifest,'train'); val_rows=_load_rows(args.manifest,'val'); train_set=SafeOpacityDataset(train_rows,args.data_root,size=320,train=True); val_set=SafeOpacityDataset(val_rows,args.data_root,size=320,train=False); train_loader=_loader(train_set,batch_size=8,workers=0,seed=args.seed,balanced=False); val_loader=_loader(val_set,batch_size=8,workers=0,seed=args.seed,balanced=False)
    base=torch.load(args.head_checkpoint,map_location='cpu',weights_only=False); model=FineTuneModel(base['feature_mean'],base['feature_std']); model.head.load_state_dict(base['head_state_dict']); source=torch.load(args.encoder_checkpoint,map_location='cpu',weights_only=False); encoder_state={k.removeprefix('encoder.'):v for k,v in source['state_dict'].items() if k.startswith('encoder.')}; model.encoder.load_state_dict(encoder_state,strict=True); model.to(device); model.encoder.requires_grad_(False)
    counts=torch.bincount(torch.tensor([int(r['ccs_grade']) for r in train_rows]),minlength=4).float(); weights=counts.pow(-.35); weights=(weights/weights.mean()).to(device); optimizer=torch.optim.AdamW([{'params':model.head.parameters(),'lr':7e-5},{'params':model.encoder[7].parameters(),'lr':3e-6}],weight_decay=.08); scaler=torch.amp.GradScaler('cuda'); args.output.mkdir(parents=True,exist_ok=False); history=[]; best=-math.inf; stale=0
    initial=evaluate(model,val_loader,device); initial_score=.7*initial['exact_accuracy']+.3*initial['qwk']; history.append({'epoch':0,'stage_unfrozen':False,'selection_score':initial_score,'metrics':initial}); torch.save({'architecture':'ccs.opacity-last-stage.v3','state_dict':model.state_dict(),'epoch':0,'metrics':initial},args.output/'checkpoint_best.pt'); best=initial_score
    for epoch in range(1,args.epochs+1):
        unfrozen=epoch>args.frozen_epochs; model.train(); model.encoder.eval(); model.encoder.requires_grad_(False); model.encoder[7].requires_grad_(unfrozen); model.encoder[7].train(unfrozen); running=[]
        for raw in train_loader:
            b=_move(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                feature=model.features(b['image']);
                if random.random()<.5 and feature.shape[0]>1:
                    perm=torch.randperm(feature.shape[0],device=device); lam=random.uniform(.65,.85); logits=model.forward_features(lam*feature+(1-lam)*feature[perm]); one=F.one_hot(b['opacity'],4).float(); soft=lam*one+(1-lam)*one[perm]; sample_weight=(soft*weights.unsqueeze(0)).sum(1); loss=(-(soft*F.log_softmax(logits,1)).sum(1)*sample_weight).mean()
                else:
                    logits=model.forward_features(feature); ce=F.cross_entropy(logits,b['opacity'],weight=weights,label_smoothing=.08); levels=torch.arange(4,device=device,dtype=logits.dtype); expected=(logits.softmax(1)*levels).sum(1); loss=ce+.20*F.smooth_l1_loss(expected,b['opacity'].float(),beta=.75)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(list(model.head.parameters())+list(model.encoder[7].parameters()),1.); scaler.step(optimizer); scaler.update(); running.append(float(loss.detach()))
        m=evaluate(model,val_loader,device); score=.7*m['exact_accuracy']+.3*m['qwk']; record={'epoch':epoch,'stage_unfrozen':unfrozen,'train_loss':sum(running)/len(running),'selection_score':score,'metrics':m}; history.append(record); print(json.dumps(record),flush=True)
        if score>best:
            best=score; stale=0; torch.save({'architecture':'ccs.opacity-last-stage.v3','state_dict':model.state_dict(),'epoch':epoch,'metrics':m},args.output/'checkpoint_best.pt')
        else: stale+=1
        (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        if unfrozen and stale>=3: break
    (args.output/'run_summary.json').write_text(json.dumps({'status':'complete','best_selection_score':best,'epochs_completed':len(history)-1,'test_accessed':False},indent=2)+'\n')
if __name__=='__main__': main()
