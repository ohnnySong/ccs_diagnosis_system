#!/usr/bin/env python3
"""Patient-group CV regularized linear opacity specialist on frozen features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

from ccs_model.metrics_v4 import multiclass_metrics
from ccs_model.train_document_v1 import OPACITY_NAMES


def build(components, c):
    return Pipeline([
        ('scale',StandardScaler()),
        ('pca',PCA(n_components=components,random_state=20260924)),
        ('classifier',LogisticRegression(C=c,class_weight='balanced',max_iter=2000,solver='lbfgs')),
    ])


def main():
    p=argparse.ArgumentParser(); p.add_argument('--feature-dir',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    chunks=[torch.load(path,map_location='cpu',weights_only=False) for path in sorted(args.feature_dir.glob('chunk_*.pt'))]
    x=torch.cat([c['features'] for c in chunks]).numpy(); y=torch.cat([c['labels'] for c in chunks]).numpy(); splits=np.asarray(sum([c['splits'] for c in chunks],[]))
    rows=[json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    groups=np.asarray([r['patient_group_id'] for r in rows])
    train=splits=='train'; val=splits=='val'; x_train=x[train]; y_train=y[train]; g_train=groups[train]
    search=[]; cv=GroupKFold(n_splits=5)
    for components in (32,64,128):
        for c in (0.003,0.01,0.03,0.1,0.3):
            scores=[]
            for fit_idx,score_idx in cv.split(x_train,y_train,g_train):
                model=build(components,c); model.fit(x_train[fit_idx],y_train[fit_idx]); scores.append(f1_score(y_train[score_idx],model.predict(x_train[score_idx]),average='macro',zero_division=0))
            search.append({'components':components,'C':c,'cv_macro_f1_mean':float(np.mean(scores)),'cv_macro_f1_std':float(np.std(scores))})
            print(search[-1],flush=True)
    best=max(search,key=lambda z:(z['cv_macro_f1_mean'],-z['components'],-z['C']))
    model=build(best['components'],best['C']); model.fit(x_train,y_train); pred=model.predict(x[val]); metrics=multiclass_metrics(y[val].tolist(),pred.tolist(),OPACITY_NAMES)
    args.output.mkdir(parents=True,exist_ok=False); joblib.dump(model,args.output/'opacity_logreg_v3.joblib')
    report={'schema_version':'ccs.opacity-logreg.v3','selection':'5-fold patient-group CV on training split only','best_config':best,'search':search,'validation':metrics,'train_records':int(train.sum()),'validation_records':int(val.sum()),'test_accessed':False,'encoder_checkpoint':'ccs_013_area_v4/full_wtw_seed20260922/checkpoint_best.pt'}
    (args.output/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
