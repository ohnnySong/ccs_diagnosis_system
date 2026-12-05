#!/usr/bin/env python3
"""Evaluate light/moderate/severe classes derived from predicted opening area."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ccs_model.architecture_v4 import CcsMultiTaskV4
from ccs_model.metrics_v4 import area_metrics, severity_metrics
from ccs_model.train_v4 import CcsDataset, _load_rows, _loader, _move


def area_class(area_mm2: float) -> int:
    """Light >16, moderate (12,16], severe <=12 square millimetres."""

    if area_mm2 <= 12.0:
        return 2
    if area_mm2 <= 16.0:
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    rows = _load_rows(args.manifest, "val")
    dataset = CcsDataset(rows, args.data_root, size=args.image_size, train=False)
    loader = _loader(
        dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=20260922,
        balanced=False,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CcsMultiTaskV4(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()

    references_area: list[float] = []
    predictions_area: list[float] = []
    with torch.no_grad():
        for raw in loader:
            batch = _move(raw, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
            references_area.extend(float(value) for value in batch["area_mm2"].cpu())
            predictions_area.extend(float(value) for value in output.opening_area_mm2.cpu())

    references_grade = [area_class(value) for value in references_area]
    predictions_grade = [area_class(value) for value in predictions_area]
    report = {
        "schema_version": "ccs.area-derived-grading.v4.validation.v1",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "scope": "internal_validation",
        "record_count": len(rows),
        "test_accessed": False,
        "class_definition": {
            "light": "opening_area_mm2 > 16",
            "moderate": "12 < opening_area_mm2 <= 16",
            "severe": "opening_area_mm2 <= 12",
        },
        "reference_support": {
            "light": references_grade.count(0),
            "moderate": references_grade.count(1),
            "severe": references_grade.count(2),
        },
        "predicted_support": {
            "light": predictions_grade.count(0),
            "moderate": predictions_grade.count(1),
            "severe": predictions_grade.count(2),
        },
        "grading": severity_metrics(references_grade, predictions_grade),
        "continuous_area": area_metrics(references_area, predictions_area),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
