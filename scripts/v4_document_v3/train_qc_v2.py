#!/usr/bin/env python3
"""Train end-to-end zero-leakage NA Quality Gate v2 (ConvNeXt-Tiny + Swin-V2-T).

Strictly development-only (1011 train / 336 val / 337 frozen internal test).
NEVER accesses external data.
Selects ensemble weight and Youden's J threshold strictly on val (336) to maximize
Balanced Accuracy, then evaluates ONCE on internal test (337).
WSL-safe: pure-tensor augmentations, uint8 cache, num_workers=0, bfloat16 AMP.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    Swin_V2_T_Weights,
    convnext_tiny,
    swin_v2_t,
)
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "working_files/ccs_qc_v2/qc_dev_320"
OUT = ROOT / "outputs/ccs_qc_v2_20261212"
CKPT_DIR = OUT / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


class QCNetV2(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.40) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "convnext_tiny":
            w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = convnext_tiny(weights=w, stochastic_depth_prob=0.20)
            self.features = net.features
            dim = 768
        elif backbone == "swin_v2_t":
            w = Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
            net = swin_v2_t(weights=w)
            self.features = net.features
            self.norm = net.norm
            dim = 768
        else:
            raise ValueError(backbone)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "swin_v2_t":
            if x.shape[-2:] != (256, 256):
                x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            f = self.norm(self.features(x)).permute(0, 3, 1, 2).contiguous()
        else:
            f = self.features(x)
        avg = F.adaptive_avg_pool2d(f, 1).flatten(1)
        mx = F.adaptive_max_pool2d(f, 1).flatten(1)
        return self.head(torch.cat((avg, mx), dim=1)).squeeze(1)


class QCTensorDataset(Dataset):
    """Pure-tensor uint8 dataset (WSL-safe). Note: NO blur aug because blur is a real NA cue."""

    def __init__(self, rows: list[dict], root: Path, train: bool) -> None:
        self.rows = rows
        self.train = train
        self.tensors = []
        for r in rows:
            with Image.open(root / r["local_image_path"]) as im:
                self.tensors.append(TF.pil_to_tensor(im.convert("RGB")))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        t = self.tensors[idx].float().div_(255.0)
        if self.train:
            if random.random() < 0.5:
                t = t.flip(-1)
            if random.random() < 0.5:
                t = t.flip(-2)
            scale = random.uniform(0.86, 1.16)
            angle = random.uniform(-18.0, 18.0)
            tx = int(round(random.uniform(-0.05, 0.05) * t.shape[-1]))
            ty = int(round(random.uniform(-0.05, 0.05) * t.shape[-2]))
            t = TF.affine(
                t, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR, fill=0.0,
            )
            # Moderate photometric/white-balance domain randomization (preserve extreme exposure cues)
            brightness = random.uniform(0.82, 1.20)
            contrast = random.uniform(0.82, 1.20)
            m = t.mean(dim=(-2, -1), keepdim=True)
            t = ((t - m) * contrast + m) * brightness
            if random.random() < 0.5:
                gain = torch.tensor(
                    [random.uniform(0.90, 1.10), random.uniform(0.93, 1.07), random.uniform(0.90, 1.10)],
                    dtype=t.dtype,
                ).view(3, 1, 1)
                t = t * gain
            t = t.clamp(0.0, 1.0)
        t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
        return {"image": t, "label": torch.tensor(float(self.rows[idx]["quality_label"]), dtype=torch.float32)}


def binary_qc_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tp = int(((y_true == 1) & (pred == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1_na = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_ok = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    return {
        "threshold": float(threshold),
        "confusion_matrix_gradable_NA": [[tn, fp], [fn, tp]],
        "tn_gradable_pass": tn, "fp_gradable_reject": fp,
        "fn_NA_pass": fn, "tp_NA_reject": tp,
        "accuracy": (tn + tp) / len(y_true),
        "balanced_accuracy": 0.5 * (sens + spec),
        "macro_f1": 0.5 * (f1_na + f1_ok),
        "NA_sensitivity_recall": sens,
        "gradable_specificity": spec,
        "NA_precision_ppv": ppv,
        "gradable_npv": npv,
        "NA_f1": f1_na,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "auprc": float(average_precision_score(y_true, probs)),
    }


@torch.inference_mode()
def predict_probs(model: nn.Module, tensors_u8: list[torch.Tensor], device: torch.device, tta4: bool = False, batch_size: int = 32) -> np.ndarray:
    model.eval()
    views = [lambda x: x]
    if tta4:
        views = [lambda x: x, lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.flip(-1).flip(-2)]
    all_view_probs = []
    use_amp = device.type == "cuda"
    for fn in views:
        xs = torch.stack([TF.normalize(fn(t.float().div_(255.0)), IMAGENET_MEAN, IMAGENET_STD) for t in tensors_u8])
        probs = []
        for s in range(0, len(xs), batch_size):
            xb = xs[s : s + batch_size].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            probs.append(torch.sigmoid(logits.float()).cpu())
        all_view_probs.append(torch.cat(probs).numpy())
    return np.mean(all_view_probs, axis=0)


def find_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 141):
        pred = (probs >= t).astype(int)
        sens = ((y_true == 1) & (pred == 1)).sum() / max(1, (y_true == 1).sum())
        spec = ((y_true == 0) & (pred == 0)).sum() / max(1, (y_true == 0).sum())
        ba = 0.5 * (sens + spec)
        if ba > best_ba + 1e-9:
            best_ba = ba
            best_t = float(t)
    return best_t


def train_member(
    backbone: str,
    seed: int,
    train_rows: list[dict],
    val_tensors_u8: list[torch.Tensor],
    val_y: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> tuple[dict, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds = QCTensorDataset(train_rows, DATA_DIR, train=True)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), generator=gen)

    model = QCNetV2(backbone, pretrained=True, dropout=0.40).to(device)
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 4e-5, "weight_decay": 0.05},
        {"params": head_params, "lr": 3e-4, "weight_decay": 0.05},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    n_pos = sum(int(r["quality_label"]) == 1 for r in train_rows)
    n_neg = len(train_rows) - n_pos
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], device=device)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    best_val_m = None
    stale = 0
    t0 = time.time()
    use_amp = device.type == "cuda"

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            y_smooth = y * 0.96 + 0.02
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y_smooth, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_probs = predict_probs(model, val_tensors_u8, device, tta4=False)
        tau = find_youden_threshold(val_y, val_probs)
        m = binary_qc_metrics(val_y, val_probs, tau)
        score = 0.50 * m["roc_auc"] + 0.50 * m["balanced_accuracy"]
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = ep
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            best_val_m = m
            stale = 0
        else:
            stale += 1
        if ep % 5 == 0 or ep == best_epoch or ep == epochs:
            print(
                f"[QC {backbone:13s} s={seed}] ep={ep:02d}/{epochs} loss={np.mean(losses):.4f} "
                f"val_auc={m['roc_auc']:.4f} val_bal_acc={m['balanced_accuracy']:.4f} "
                f"(sens={m['NA_sensitivity_recall']:.3f} spec={m['gradable_specificity']:.3f} t={tau:.2f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if stale >= 10 and ep >= 15:
            break

    ckpt_path = CKPT_DIR / f"qc_{backbone}_seed{seed}.pt"
    torch.save({"backbone": backbone, "seed": seed, "best_epoch": best_epoch, "best_val_metrics": best_val_m, "state_dict": best_state}, ckpt_path)
    meta = {
        "backbone": backbone, "seed": seed, "best_epoch": best_epoch,
        "val_auc": best_val_m["roc_auc"], "val_bal_acc": best_val_m["balanced_accuracy"],
        "path": str(ckpt_path.relative_to(ROOT)), "sha256": sha256(ckpt_path),
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261211, 20261212])
    args = parser.parse_args()

    torch.autograd.set_multithreading_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"QC v2 training device: {device}", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in (DATA_DIR / "manifest.jsonl").read_text().splitlines() if l.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    val_y = np.array([int(r["quality_label"]) for r in val_rows])
    test_y = np.array([int(r["quality_label"]) for r in test_rows])

    val_tensors_u8 = []
    for r in val_rows:
        with Image.open(DATA_DIR / r["local_image_path"]) as im:
            val_tensors_u8.append(TF.pil_to_tensor(im.convert("RGB")))
    test_tensors_u8 = []
    for r in test_rows:
        with Image.open(DATA_DIR / r["local_image_path"]) as im:
            test_tensors_u8.append(TF.pil_to_tensor(im.convert("RGB")))

    backbones = ["convnext_tiny", "swin_v2_t"]
    val_probs_by_b = {b: [] for b in backbones}
    test_probs_by_b = {b: [] for b in backbones}
    members = []

    for b in backbones:
        for s in args.seeds:
            ckpt = CKPT_DIR / f"qc_{b}_seed{s}.pt"
            if ckpt.exists():
                saved = torch.load(ckpt, map_location="cpu", weights_only=False)
                state = saved["state_dict"]
                meta = {
                    "backbone": b, "seed": s, "best_epoch": saved["best_epoch"],
                    "val_auc": saved["best_val_metrics"]["roc_auc"],
                    "val_bal_acc": saved["best_val_metrics"]["balanced_accuracy"],
                    "path": str(ckpt.relative_to(ROOT)), "sha256": sha256(ckpt),
                }
                print(f"Loaded existing {ckpt.name}", flush=True)
            else:
                state, meta = train_member(b, s, train_rows, val_tensors_u8, val_y, device, args.epochs, args.batch_size)
            members.append(meta)
            m = QCNetV2(b, pretrained=False, dropout=0.40).to(device)
            m.load_state_dict(state, strict=True)
            val_probs_by_b[b].append(predict_probs(m, val_tensors_u8, device, tta4=True))
            test_probs_by_b[b].append(predict_probs(m, test_tensors_u8, device, tta4=True))
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

    val_avg = {b: np.mean(val_probs_by_b[b], axis=0) for b in backbones}
    test_avg = {b: np.mean(test_probs_by_b[b], axis=0) for b in backbones}

    # Select blend weight & Youden's J threshold strictly on val (336)
    best_cfg = None
    for w_cnx in (0.0, 0.35, 0.50, 0.65, 1.0):
        vp = w_cnx * val_avg["convnext_tiny"] + (1.0 - w_cnx) * val_avg["swin_v2_t"]
        tau = find_youden_threshold(val_y, vp)
        vm = binary_qc_metrics(val_y, vp, tau)
        score = 0.50 * vm["balanced_accuracy"] + 0.50 * vm["roc_auc"]
        print(f"Val blend w_cnx={w_cnx:.2f}: auc={vm['roc_auc']:.4f} bal_acc={vm['balanced_accuracy']:.4f} sens={vm['NA_sensitivity_recall']:.4f} spec={vm['gradable_specificity']:.4f} tau={tau:.3f}", flush=True)
        if best_cfg is None or score > best_cfg["score"]:
            best_cfg = {"w_cnx": w_cnx, "w_swin": 1.0 - w_cnx, "threshold": tau, "val_metrics": vm, "score": score}

    # One-shot internal test evaluation (337 images)
    tp = best_cfg["w_cnx"] * test_avg["convnext_tiny"] + best_cfg["w_swin"] * test_avg["swin_v2_t"]
    test_metrics = binary_qc_metrics(test_y, tp, best_cfg["threshold"])
    print("\n=== QC v2 FROZEN INTERNAL TEST (337) ===", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)

    plan = {
        "schema_version": "ccs.qc-v2.frozen-plan",
        "external_data_accessed": False,
        "backbone_weights": {"convnext_tiny": best_cfg["w_cnx"], "swin_v2_t": best_cfg["w_swin"]},
        "use_tta4": True,
        "threshold": best_cfg["threshold"],
        "threshold_selection_rule": "Youden J (maximize balanced accuracy) on development val (336)",
        "members": members,
        "val_metrics_336": best_cfg["val_metrics"],
        "internal_test_metrics_337": test_metrics,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_qc_v2.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
