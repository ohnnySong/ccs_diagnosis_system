#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score,roc_auc_score
import torch
from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES
from ccs_model.train_opacity_ordinal_v4 import OrdinalHead,fused_probability,load
def main():
 p=argparse.ArgumentParser(); p.add_argument('--feature-dir',type=Path,required=True); p.add_argument('--runs-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args(); x,y,splits=load(args.feature_dir); val=torch.tensor([s=='val' for s in splits]); x=x[val]; y=y[val]; probs=[]; members=[]
 for path in sorted(args.runs_root.glob('ordinal_seed*/checkpoint_best.pt')):
  c=torch.load(path,map_location='cpu',weights_only=False); m=OrdinalHead(); m.load_state_dict(c['state_dict']); m.eval();
  with torch.no_grad(): cl,ol=m((x-c['feature_mean'])/c['feature_std']); probs.append(fused_probability(cl,ol))
  members.append({'path':str(path),'epoch':c['epoch'],'macro_f1':c['metrics']['macro_f1']})
 probability=torch.stack(probs).mean(0); pred=probability.argmax(1); metrics=multiclass_metrics(y.tolist(),pred.tolist(),OPACITY_NAMES); metrics['qwk']=float(cohen_kappa_score(y.tolist(),pred.tolist(),weights='quadratic')); one=np.eye(4)[y.numpy()]; report={'schema_version':'ccs.opacity-ordinal-ensemble.v4','members':members,'validation':metrics,'macro_roc_auc_ovr':float(roc_auc_score(one,probability.numpy(),average='macro',multi_class='ovr')),'test_accessed':False}; args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
