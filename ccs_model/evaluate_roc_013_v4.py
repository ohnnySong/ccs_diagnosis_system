#!/usr/bin/env python3
"""Aggregate one-vs-rest ROC-AUC for CCS grade 0, 1, and merged 2/3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from ccs_model.architecture_v4 import CcsMultiTaskV4
from ccs_model.train_013_v4 import GRADE_MAPPING, GRADE_NAMES
from ccs_model.train_v4 import CcsDataset, _load_rows, _loader, _move


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda")
    rows = _load_rows(args.manifest, "val")
    dataset = CcsDataset(
        rows,
        args.data_root,
        size=args.image_size,
        train=False,
        grade_mapping=GRADE_MAPPING,
    )
    loader = _loader(
        dataset,
        batch_size=args.batch_size,
        workers=0,
        seed=20260922,
        balanced=False,
        grade_mapping=GRADE_MAPPING,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CcsMultiTaskV4(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()

    labels: list[int] = []
    probabilities: list[list[float]] = []
    with torch.no_grad():
        for raw in loader:
            batch = _move(raw, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
            labels.extend(int(value) for value in batch["severity"].cpu())
            probabilities.extend(output.severity_probabilities.float().cpu().tolist())

    y = np.asarray(labels)
    p = np.asarray(probabilities)
    one_hot = np.eye(len(GRADE_NAMES), dtype=np.int64)[y]
    per_class = {}
    for index, name in enumerate(GRADE_NAMES):
        per_class[name] = {
            "roc_auc_ovr": float(roc_auc_score(one_hot[:, index], p[:, index])),
            "average_precision_ovr": float(
                average_precision_score(one_hot[:, index], p[:, index])
            ),
            "positive_records": int(one_hot[:, index].sum()),
            "negative_records": int((1 - one_hot[:, index]).sum()),
        }
    report = {
        "schema_version": "ccs.grade-0-1-23.roc.v1",
        "scope": "internal_validation",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "record_count": len(labels),
        "macro_roc_auc_ovr": float(
            roc_auc_score(one_hot, p, average="macro", multi_class="ovr")
        ),
        "weighted_roc_auc_ovr": float(
            roc_auc_score(one_hot, p, average="weighted", multi_class="ovr")
        ),
        "per_class": per_class,
        "test_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
