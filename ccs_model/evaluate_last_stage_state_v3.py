#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from sklearn.metrics import cohen_kappa_score
from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES
from ccs_model.train_opacity_last_stage_v3 import FineTuneModel,evaluate
from ccs_model.train_opacity_features_v2 import Head
from ccs_model.train_opacity_v2 import SafeOpacityDataset
from ccs_model.train_v4 import _load_rows,_loader
def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--head-checkpoint',type=Path,required=True); p.add_argument('--state',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args(); base=torch.load(args.head_checkpoint,map_location='cpu',weights_only=False); model=FineTuneModel(base['feature_mean'],base['feature_std']); state=torch.load(args.state,map_location='cpu',weights_only=False); model.load_state_dict(state['model_state_dict']); model.cuda().eval(); rows=_load_rows(args.manifest,'val'); ds=SafeOpacityDataset(rows,args.data_root,size=320,train=False); loader=_loader(ds,batch_size=8,workers=0,seed=20260930,balanced=False); metrics=evaluate(model,loader,torch.device('cuda')); report={'epoch':state['epoch'],'cursor':state['cursor'],'validation':metrics,'test_accessed':False}; args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
