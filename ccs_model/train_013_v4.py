#!/usr/bin/env python3
"""Train CCS grade 0, grade 1, and merged grade 2/3 with area regression."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from ccs_model.architecture_v4 import CcsMultiTaskV4
from ccs_model.evaluate_area_grading_v4 import area_class
from ccs_model.metrics_v4 import area_metrics, multiclass_metrics
from ccs_model.train_v4 import CcsDataset, _load_rows, _loader, _move


GRADE_NAMES = ("grade_0", "grade_1", "grade_2_or_3")
AREA_GRADE_NAMES = ("light", "moderate", "severe")
GRADE_MAPPING = "grade_0_grade_1_grade_2_or_3"


def _loss(
    output,
    target,
    area_mm2,
    wtw_mm,
    class_weights=None,
    area_threshold_weights=None,
):
    classification = F.cross_entropy(
        output.severity_logits,
        target,
        weight=class_weights,
        label_smoothing=0.03,
    )
    indices = torch.arange(3, device=target.device, dtype=torch.float32)
    expected = (output.severity_probabilities * indices).sum(dim=1)
    ordinal = F.smooth_l1_loss(expected, target.float(), beta=0.5)
    target_fraction = area_mm2 / wtw_mm.square()
    predicted_fraction = output.opening_area_mm2 / wtw_mm.square()
    area = F.smooth_l1_loss(predicted_fraction, target_fraction, beta=0.02)
    boundary = area.new_zeros(())
    if area_threshold_weights is not None:
        losses = []
        for index, threshold in enumerate((12.0, 16.0)):
            boundary_target = (area_mm2 > threshold).float()
            boundary_logit = (output.opening_area_mm2 - threshold) / 2.0
            negative_weight, positive_weight = area_threshold_weights[index]
            sample_weight = torch.where(
                boundary_target > 0,
                positive_weight,
                negative_weight,
            )
            losses.append(
                F.binary_cross_entropy_with_logits(
                    boundary_logit,
                    boundary_target,
                    weight=sample_weight,
                )
            )
        boundary = torch.stack(losses).mean()
    total = 0.75 * classification + 0.15 * ordinal + 3.0 * area + 0.25 * boundary
    return total


def _evaluate(model, loader, device, class_weights, area_threshold_weights):
    model.eval()
    references_grade = []
    predictions_grade = []
    references_area = []
    predictions_area = []
    losses = []
    with torch.no_grad():
        for raw in loader:
            batch = _move(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
                loss = _loss(
                    output,
                    batch["severity"],
                    batch["area_mm2"],
                    batch["wtw_mm"],
                    class_weights,
                    area_threshold_weights,
                )
            losses.append(float(loss))
            references_grade.extend(int(x) for x in batch["severity"].cpu())
            predictions_grade.extend(int(x) for x in output.severity_logits.argmax(1).cpu())
            references_area.extend(float(x) for x in batch["area_mm2"].cpu())
            predictions_area.extend(float(x) for x in output.opening_area_mm2.cpu())
    grade = multiclass_metrics(references_grade, predictions_grade, GRADE_NAMES)
    area = area_metrics(references_area, predictions_area)
    area_reference_grade = [area_class(x) for x in references_area]
    area_prediction_grade = [area_class(x) for x in predictions_area]
    area_grading = multiclass_metrics(
        area_reference_grade, area_prediction_grade, AREA_GRADE_NAMES
    )
    mae_score = max(0.0, 1.0 - area["mae_mm2"] / 10.0)
    rmse_score = max(0.0, 1.0 - area["rmse_mm2"] / 12.0)
    score = (
        0.50 * mae_score
        + 0.20 * rmse_score
        + 0.20 * grade["macro_f1"]
        + 0.10 * grade["balanced_accuracy"]
    )
    return {
        "loss": sum(losses) / len(losses),
        "selection_score": score,
        "selection_components": {
            "area_mae_score_weight": 0.50,
            "area_rmse_score_weight": 0.20,
            "grade_macro_f1_weight": 0.20,
            "grade_balanced_accuracy_weight": 0.10,
        },
        "grade_0_1_23": grade,
        "continuous_area": area,
        "area_derived_light_moderate_severe": {
            "definition": {
                "light": "area > 16 mm2",
                "moderate": "12 < area <= 16 mm2",
                "severe": "area <= 12 mm2",
            },
            "reference_support": {
                name: area_reference_grade.count(i)
                for i, name in enumerate(AREA_GRADE_NAMES)
            },
            "predicted_support": {
                name: area_prediction_grade.count(i)
                for i, name in enumerate(AREA_GRADE_NAMES)
            },
            "metrics": area_grading,
        },
    }


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    train_rows = _load_rows(args.manifest, "train")
    val_rows = _load_rows(args.manifest, "val")
    train_set = CcsDataset(
        train_rows,
        args.data_root,
        size=args.image_size,
        train=True,
        grade_mapping=GRADE_MAPPING,
    )
    val_set = CcsDataset(
        val_rows,
        args.data_root,
        size=args.image_size,
        train=False,
        grade_mapping=GRADE_MAPPING,
    )
    train_targets = [min(int(row["ccs_grade"]), 2) for row in train_rows]
    class_counts = torch.bincount(torch.tensor(train_targets), minlength=3).float()
    class_weights = torch.sqrt(class_counts.sum() / class_counts)
    class_weights = (class_weights / class_weights.mean()).to(device)
    threshold_weights = []
    train_area = torch.tensor(
        [float(row["opening_area_mm2"]) for row in train_rows],
        dtype=torch.float32,
    )
    for threshold in (12.0, 16.0):
        positive = int((train_area > threshold).sum())
        negative = len(train_area) - positive
        threshold_weights.append(
            [
                min(10.0, len(train_area) / (2.0 * negative)),
                min(10.0, len(train_area) / (2.0 * positive)),
            ]
        )
    area_threshold_weights = torch.tensor(
        threshold_weights, dtype=torch.float32, device=device
    )
    train_loader = _loader(
        train_set,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        balanced=False,
        grade_mapping=GRADE_MAPPING,
    )
    val_loader = _loader(
        val_set,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        balanced=False,
        grade_mapping=GRADE_MAPPING,
    )
    model = CcsMultiTaskV4(pretrained=not args.no_pretrained).to(device)
    for module in (model.decoder, model.opening_head, model.wtw_endpoint_head, model.binary_head):
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.backbone_lr},
            {"params": model.severity_head.parameters(), "lr": args.head_lr},
            {"params": model.area_fraction_head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.backbone_lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    best_score = -math.inf
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for module in (model.decoder, model.opening_head, model.wtw_endpoint_head, model.binary_head):
            module.eval()
        running = []
        for raw in train_loader:
            batch = _move(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
                loss = _loss(
                    output,
                    batch["severity"],
                    batch["area_mm2"],
                    batch["wtw_mm"],
                    class_weights,
                    area_threshold_weights,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running.append(float(loss.detach()))
        scheduler.step()
        validation = _evaluate(
            model,
            val_loader,
            device,
            class_weights,
            area_threshold_weights,
        )
        record = {
            "epoch": epoch,
            "train_loss": sum(running) / len(running),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        checkpoint = {
            "architecture": "ccs.grade-0-1-23-area.v4",
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "validation": validation,
            "class_definition": {
                "grade_0": [0],
                "grade_1": [1],
                "grade_2_or_3": [2, 3],
            },
            "class_weights": [float(value) for value in class_weights.cpu()],
            "area_threshold_weights": area_threshold_weights.cpu().tolist(),
            "selection_priority": "70_percent_continuous_area_30_percent_grade",
        }
        torch.save(checkpoint, args.output / "checkpoint_last.pt")
        if validation["selection_score"] > best_score:
            best_score = float(validation["selection_score"])
            stale = 0
            torch.save(checkpoint, args.output / "checkpoint_best.pt")
        else:
            stale += 1
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if stale >= args.patience:
            break
    (args.output / "run_summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "best_selection_score": best_score,
                "epochs_completed": len(history),
                "train_records": len(train_rows),
                "validation_records": len(val_rows),
                "test_accessed": False,
                "class_weights": [float(value) for value in class_weights.cpu()],
                "area_threshold_weights": area_threshold_weights.cpu().tolist(),
                "selection_priority": "70_percent_continuous_area_30_percent_grade",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--no-pretrained", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
