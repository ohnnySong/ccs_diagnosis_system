#!/usr/bin/env python3
"""Train a regularized opacity specialist selected only by opacity Macro-F1."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.opacity_regularized_v2 import OpacityRegularizedV2
from ccs_model.train_document_v1 import DocumentDataset, OPACITY_NAMES
from ccs_model.train_v4 import _load_rows, _loader, _move


def _class_weights(rows, device):
    counts = torch.bincount(torch.tensor([int(r["ccs_grade"]) for r in rows]), minlength=4).float()
    weights = counts.pow(-0.35)
    return (weights / weights.mean()).to(device)


class SafeOpacityDataset(DocumentDataset):
    """Avoid the WSL SIMD crash in PIL rotation/hue augmentation."""

    def _image(self, path):
        training = self.train
        self.train = False
        try:
            tensor = super()._image(path)
        finally:
            self.train = training
        if training and random.random() < 0.5:
            tensor = tensor.flip(-1)
        return tensor


def _soft_cross_entropy(logits, targets, weights):
    log_probability = F.log_softmax(logits, dim=1)
    sample_weight = (targets * weights.unsqueeze(0)).sum(1)
    return (-(targets * log_probability).sum(1) * sample_weight).mean()


def _loss(logits, target, weights):
    categorical = F.cross_entropy(logits, target, weight=weights, label_smoothing=0.08)
    levels = torch.arange(4, device=logits.device, dtype=logits.dtype)
    expected = (torch.softmax(logits, dim=1) * levels).sum(1)
    ordinal = F.smooth_l1_loss(expected, target.float(), beta=0.75)
    return categorical + 0.20 * ordinal


def _evaluate(model, loader, device):
    reference=[]; prediction=[]; losses=[]
    model.eval()
    with torch.no_grad():
        for raw in loader:
            batch=_move(raw,device)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                logits=model(batch["image"])
                loss=F.cross_entropy(logits,batch["opacity"])
            losses.append(float(loss)); reference += [int(x) for x in batch["opacity"].cpu()]; prediction += [int(x) for x in logits.argmax(1).cpu()]
    return sum(losses)/len(losses), multiclass_metrics(reference,prediction,OPACITY_NAMES)


def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.autograd.set_multithreading_enabled(False)
    device=torch.device("cuda")
    train_rows=_load_rows(args.manifest,"train"); val_rows=_load_rows(args.manifest,"val")
    train_set=SafeOpacityDataset(train_rows,args.data_root,size=args.image_size,train=True)
    val_set=SafeOpacityDataset(val_rows,args.data_root,size=args.image_size,train=False)
    train_loader=_loader(train_set,batch_size=args.batch_size,workers=args.workers,seed=args.seed,balanced=False)
    val_loader=_loader(val_set,batch_size=args.batch_size,workers=args.workers,seed=args.seed,balanced=False)
    model=OpacityRegularizedV2(dropout=args.dropout,hidden=args.hidden).to(device)
    source=torch.load(args.encoder_checkpoint,map_location="cpu",weights_only=False)
    encoder_state={k.removeprefix("encoder."):v for k,v in source["state_dict"].items() if k.startswith("encoder.")}
    model.encoder.load_state_dict(encoder_state,strict=True); model.encoder.requires_grad_(False); model.encoder.eval()
    weights=_class_weights(train_rows,device)
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr*0.05)
    scaler=torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True,exist_ok=False)
    history=[]; best=-math.inf; stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); model.encoder.eval(); running=[]
        for raw in train_loader:
            batch=_move(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                feature=model.extract_features(batch["image"])
                if random.random() < args.mixup_probability and feature.shape[0] > 1:
                    # Avoid the WSL/NumPy beta-sampler SIGFPE observed on this host.
                    lam=random.uniform(0.65,0.85)
                    order=torch.randperm(feature.shape[0],device=device)
                    mixed=lam*feature+(1-lam)*feature[order]
                    logits=model.forward_features(mixed)
                    one_hot=F.one_hot(batch["opacity"],4).float()
                    soft_target=lam*one_hot+(1-lam)*one_hot[order]
                    loss=_soft_cross_entropy(logits,soft_target,weights)
                else:
                    logits=model.forward_features(feature)
                    loss=_loss(logits,batch["opacity"],weights)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.0); scaler.step(optimizer); scaler.update(); running.append(float(loss.detach()))
        scheduler.step(); val_loss,metrics=_evaluate(model,val_loader,device)
        score=0.70*metrics["macro_f1"]+0.30*metrics["balanced_accuracy"]
        record={"epoch":epoch,"train_loss":sum(running)/len(running),"validation_loss":val_loss,"selection_score":score,"metrics":metrics}
        history.append(record); print(json.dumps(record),flush=True)
        checkpoint={"architecture":"ccs.opacity-regularized.v2","state_dict":model.state_dict(),"epoch":epoch,"validation_loss":val_loss,"metrics":metrics,"config":{"dropout":args.dropout,"hidden":args.hidden,"mixup_alpha":args.mixup_alpha,"mixup_probability":args.mixup_probability,"weight_decay":args.weight_decay,"lr":args.lr}}
        torch.save(checkpoint,args.output/"checkpoint_last.pt")
        if score>best:
            best=float(score); stale=0; torch.save(checkpoint,args.output/"checkpoint_best.pt")
        else: stale+=1
        (args.output/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        if stale>=args.patience: break
    (args.output/"run_summary.json").write_text(json.dumps({"status":"complete","best_selection_score":best,"epochs_completed":len(history),"train_records":len(train_rows),"validation_records":len(val_rows),"selection":"70% opacity Macro-F1 + 30% opacity balanced accuracy","test_accessed":False},indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-root",type=Path,required=True); p.add_argument("--manifest",type=Path,required=True); p.add_argument("--encoder-checkpoint",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--image-size",type=int,default=320); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--workers",type=int,default=2); p.add_argument("--epochs",type=int,default=40); p.add_argument("--patience",type=int,default=7); p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--weight-decay",type=float,default=0.10); p.add_argument("--dropout",type=float,default=0.55); p.add_argument("--hidden",type=int,default=128); p.add_argument("--mixup-alpha",type=float,default=0.3); p.add_argument("--mixup-probability",type=float,default=0.5); p.add_argument("--seed",type=int,default=20260924); train(p.parse_args())
if __name__=="__main__": main()
