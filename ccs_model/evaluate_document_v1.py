#!/usr/bin/env python3
"""Evaluate document-aligned CCS outputs on aggregate internal validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from ccs_model.architecture_document_v1 import CcsDocumentMultiTaskV1
from ccs_model.metrics_v4 import area_metrics, multiclass_metrics
from ccs_model.train_document_v1 import (
    CONTRACTION_NAMES,
    OPACITY_NAMES,
    DocumentDataset,
    contraction_class,
)
from ccs_model.train_v4 import _load_rows, _loader, _move


def ranking(labels, probabilities, names):
    y = np.asarray(labels)
    p = np.asarray(probabilities)
    one_hot = np.eye(len(names), dtype=np.int64)[y]
    per_class = {}
    for index, name in enumerate(names):
        per_class[name] = {
            "roc_auc_ovr": float(roc_auc_score(one_hot[:, index], p[:, index])),
            "average_precision_ovr": float(average_precision_score(one_hot[:, index], p[:, index])),
        }
    return {
        "macro_roc_auc_ovr": float(roc_auc_score(one_hot, p, average="macro", multi_class="ovr")),
        "weighted_roc_auc_ovr": float(roc_auc_score(one_hot, p, average="weighted", multi_class="ovr")),
        "per_class": per_class,
    }


def final_ccs(opacity, area):
    if opacity != 3 or area > 20.0:
        return 0
    return 1 if area > 16.0 else 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = _load_rows(args.manifest, "val")
    dataset = DocumentDataset(rows, args.data_root, size=320, train=False)
    loader = _loader(dataset, batch_size=8, workers=2, seed=20260923, balanced=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CcsDocumentMultiTaskV1(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    device = torch.device("cuda")
    model.to(device).eval()
    opacity_ref=[]; opacity_pred=[]; opacity_prob=[]
    contraction_ref=[]; contraction_pred=[]; contraction_prob=[]
    area_ref=[]; area_pred=[]
    with torch.no_grad():
        for raw in loader:
            batch = _move(raw, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch["image"], batch["wtw_mm"])
            opacity_ref += [int(x) for x in batch["opacity"].cpu()]
            opacity_pred += [int(x) for x in output.opacity_logits.argmax(1).cpu()]
            opacity_prob += output.opacity_probabilities.float().cpu().tolist()
            contraction_ref += [int(x) for x in batch["contraction"].cpu()]
            contraction_pred += [int(x) for x in output.contraction_logits.argmax(1).cpu()]
            contraction_prob += output.contraction_probabilities.float().cpu().tolist()
            area_ref += [float(x) for x in batch["area_mm2"].cpu()]
            area_pred += [float(x) for x in output.opening_area_mm2.cpu()]
    area_derived_pred = [contraction_class(x) for x in area_pred]
    final_ref = [final_ccs(o, a) for o, a in zip(opacity_ref, area_ref, strict=True)]
    final_pred = [final_ccs(o, a) for o, a in zip(opacity_pred, area_pred, strict=True)]
    report = {
        "schema_version": "ccs.document-aligned.validation.v1",
        "scope": "internal_validation_image_level_patient_eye_disjoint",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "records": len(rows),
        "opacity_0_1_2_3": {
            "metrics": multiclass_metrics(opacity_ref, opacity_pred, OPACITY_NAMES),
            "ranking": ranking(opacity_ref, opacity_prob, OPACITY_NAMES),
        },
        "contraction_0_1_23": {
            "metrics": multiclass_metrics(contraction_ref, contraction_pred, CONTRACTION_NAMES),
            "ranking": ranking(contraction_ref, contraction_prob, CONTRACTION_NAMES),
        },
        "opening_area": area_metrics(area_ref, area_pred),
        "area_threshold_contraction": multiclass_metrics(contraction_ref, area_derived_pred, CONTRACTION_NAMES),
        "final_ccs_negative_mild_severe": multiclass_metrics(final_ref, final_pred, ("negative", "mild_positive", "severe_positive")),
        "reference_support": {
            "opacity": {str(i): opacity_ref.count(i) for i in range(4)},
            "contraction": {str(i): contraction_ref.count(i) for i in range(3)},
            "final_ccs": {str(i): final_ref.count(i) for i in range(3)},
        },
        "test_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
