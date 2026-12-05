#!/usr/bin/env python3
"""Cache inputs to the final ConvNeXt stage using stable CPU inference."""

from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from torchvision.models import convnext_tiny
from ccs_model.train_opacity_v2 import SafeOpacityDataset

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--encoder-checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--start',type=int,required=True); p.add_argument('--end',type=int,required=True); args=p.parse_args(); torch.set_num_threads(4)
 rows=[json.loads(x) for x in args.manifest.read_text().splitlines() if x.strip()]; selected=rows[args.start:args.end]; ds=SafeOpacityDataset(selected,args.data_root,size=320,train=False); encoder=convnext_tiny(weights=None).features; source=torch.load(args.encoder_checkpoint,map_location='cpu',weights_only=False); state={k.removeprefix('encoder.'):v for k,v in source['state_dict'].items() if k.startswith('encoder.')}; encoder.load_state_dict(state,strict=True); prefix=encoder[:7].eval(); maps=[]
 with torch.no_grad():
  for i in range(len(ds)): maps.append(prefix(ds[i]['image'].unsqueeze(0)).half())
 args.output.parent.mkdir(parents=True,exist_ok=True); torch.save({'start':args.start,'end':args.end,'stage7_inputs':torch.cat(maps),'labels':torch.tensor([int(r['ccs_grade']) for r in selected]),'splits':[r['split'] for r in selected]},args.output); print(args.output,len(selected),tuple(maps[0].shape),flush=True)
if __name__=='__main__': main()

