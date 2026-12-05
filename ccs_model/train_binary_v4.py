#!/usr/bin/env python3
"""Train CCS light versus moderate-or-severe with area as an auxiliary task."""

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
from ccs_model.metrics_v4 import area_metrics, binary_metrics
from ccs_model.train_v4 import CcsDataset, _load_rows, _loader, _move


def _loss(output, severity, area_mm2, wtw_mm):
    target = (severity >= 1).float()
    classification = F.binary_cross_entropy_with_logits(output.binary_logit, target)
    target_fraction = area_mm2 / wtw_mm.square()
    predicted_fraction = output.opening_area_mm2 / wtw_mm.square()
    area = F.smooth_l1_loss(predicted_fraction, target_fraction, beta=0.02)
    total = classification + area
    return total, classification, area


def _evaluate(model, loader, device):
    model.eval()
    references = []
    predictions = []
    probabilities = []
    reference_area = []
    predicted_area = []
    losses = []
    with torch.no_grad():
        for raw in loader:
            batch = _move(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
                loss, _, _ = _loss(output, batch["severity"], batch["area_mm2"], batch["wtw_mm"])
            target = (batch["severity"] >= 1).long()
            losses.append(float(loss))
            references.extend(int(x) for x in target.cpu())
            probabilities.extend(float(x) for x in output.binary_probability.cpu())
            predictions.extend(int(x >= 0.5) for x in output.binary_probability.cpu())
            reference_area.extend(float(x) for x in batch["area_mm2"].cpu())
            predicted_area.extend(float(x) for x in output.opening_area_mm2.cpu())
    classification = binary_metrics(references, predictions, probabilities)
    area = area_metrics(reference_area, predicted_area)
    score = 0.45 * classification["f1"] + 0.35 * classification["auroc"] + 0.20 * max(0.0, 1.0 - area["mae_mm2"] / 10.0)
    return {"loss": sum(losses) / len(losses), "selection_score": score, "binary": classification, "opening_area": area}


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
    train_set = CcsDataset(train_rows, args.data_root, size=args.image_size, train=True)
    val_set = CcsDataset(val_rows, args.data_root, size=args.image_size, train=False)
    train_loader = _loader(train_set, batch_size=args.batch_size, workers=args.workers, seed=args.seed, balanced=False)
    val_loader = _loader(val_set, batch_size=args.batch_size, workers=args.workers, seed=args.seed, balanced=False)
    model = CcsMultiTaskV4(pretrained=not args.no_pretrained).to(device)
    for module in (model.decoder, model.opening_head, model.wtw_endpoint_head, model.severity_head):
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.backbone_lr},
            {"params": model.binary_head.parameters(), "lr": args.head_lr},
            {"params": model.area_fraction_head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.backbone_lr * 0.05)
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    best_score = -math.inf
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for module in (model.decoder, model.opening_head, model.wtw_endpoint_head, model.severity_head):
            module.eval()
        running = []
        for raw in train_loader:
            batch = _move(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch["image"], batch["wtw_mm"], compute_geometry=False)
                loss, _, _ = _loss(output, batch["severity"], batch["area_mm2"], batch["wtw_mm"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running.append(float(loss.detach()))
        scheduler.step()
        validation = _evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": sum(running) / len(running), "validation": validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        checkpoint = {
            "architecture": "ccs.binary-area.v4",
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "validation": validation,
            "binary_definition": "light (historical grades 0/1) vs moderate_or_severe (2/3)",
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
    parser.add_argument("--workers", type=int, default=4)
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
