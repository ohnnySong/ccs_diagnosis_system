#!/usr/bin/env python3
"""Train zero-leakage 4-class Opacity v2 (ConvNeXt-Tiny + Swin-V2-T, 5-fold CV).

Strictly development-only (777 train -> 5-fold OOF -> freeze -> one-shot 177 holdout val).
NEVER accesses external data.
Optimizes class-balanced ordinal+CE loss with strong cross-camera photometric/zoom
randomization + OOF-fitted balanced-accuracy logit adjustment + 4-view TTA.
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
import sys
import time

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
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
sys.path.insert(0, str(ROOT))

from ccs_model.metrics_v4 import multiclass_metrics

DEV_ROOT = ROOT / "tmp/remote_training/ccs_reviewed_v1"
MANIFEST = DEV_ROOT / "manifest.jsonl"
OUT = ROOT / "outputs/ccs_opacity_v2_clean_20261212"
CKPT_DIR = OUT / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
OPACITY_NAMES = ("opacity_0", "opacity_1", "opacity_2", "opacity_3")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def mask_top_left(t: torch.Tensor) -> torch.Tensor:
    h, w = t.shape[-2:]
    t[:, : round(h * 0.06), : round(w * 0.35)] = 0.0
    return t


class SpatialAttnPool(nn.Module):
    def __init__(self, in_ch: int, proj_ch: int = 256) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, proj_ch, 1, bias=False),
            nn.GroupNorm(16, proj_ch),
            nn.GELU(),
        )
        self.attn = nn.Sequential(
            nn.Conv2d(proj_ch, proj_ch // 4, 1),
            nn.GELU(),
            nn.Conv2d(proj_ch // 4, 1, 1),
        )
        self.out_dim = proj_ch * 3

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        z = self.proj(fmap)
        avg = F.adaptive_avg_pool2d(z, 1).flatten(1)
        h, w = z.shape[-2:]
        center = z[:, :, h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
        cavg = F.adaptive_avg_pool2d(center, 1).flatten(1)
        wt = self.attn(z).flatten(2).softmax(dim=-1)
        ap = torch.bmm(z.flatten(2), wt.transpose(1, 2)).squeeze(-1)
        return torch.cat((avg, cavg, ap), dim=1)


class OpacityNetV2Clean(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.40) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "convnext_tiny":
            w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = convnext_tiny(weights=w, stochastic_depth_prob=0.25)
            feats = net.features
            self.frozen_stem = nn.Sequential(*list(feats[:2]))
            self.frozen_stem.requires_grad_(False)
            self.mid = nn.Sequential(*list(feats[2:5]))
            self.stage3 = feats[5]
            self.stage4 = nn.Sequential(feats[6], feats[7])
            c3, c4 = 384, 768
        elif backbone == "swin_v2_t":
            w = Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
            net = swin_v2_t(weights=w)
            feats = net.features
            self.frozen_stem = nn.Sequential(*list(feats[:2]))
            self.frozen_stem.requires_grad_(False)
            self.mid = nn.Sequential(*list(feats[2:5]))
            self.stage3 = feats[5]
            self.stage4 = nn.Sequential(feats[6], feats[7], net.norm)
            c3, c4 = 384, 768
        else:
            raise ValueError(backbone)
        self.pool3 = SpatialAttnPool(c3, 256)
        self.pool4 = SpatialAttnPool(c4, 256)
        dim = self.pool3.out_dim + self.pool4.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(192, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "swin_v2_t" and x.shape[-2:] != (256, 256):
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        x = self.frozen_stem(x)
        x = self.mid(x)
        f3 = self.stage3(x)
        f4 = self.stage4(f3)
        if self.backbone_name == "swin_v2_t":
            f3 = f3.permute(0, 3, 1, 2).contiguous()
            f4 = f4.permute(0, 3, 1, 2).contiguous()
        return self.head(torch.cat((self.pool3(f3), self.pool4(f4)), dim=1))


class OpacityAugDataset(Dataset):
    """Pure-tensor uint8 dataset (WSL-safe) with strong cross-camera color/exposure/zoom invariance."""

    def __init__(self, rows: list[dict], root: Path) -> None:
        self.rows = rows
        self.tensors = []
        for r in rows:
            with Image.open(root / r["local_image_path"]) as im:
                self.tensors.append(TF.pil_to_tensor(im.convert("RGB")))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        t = self.tensors[idx].float().div_(255.0)
        if random.random() < 0.5:
            t = t.flip(-1)
        if random.random() < 0.5:
            t = t.flip(-2)
        scale = random.uniform(0.75, 1.22)
        angle = random.uniform(-22.0, 22.0)
        tx = int(round(random.uniform(-0.07, 0.07) * t.shape[-1]))
        ty = int(round(random.uniform(-0.07, 0.07) * t.shape[-2]))
        t = TF.affine(
            t, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR, fill=0.0,
        )
        brightness = random.uniform(0.68, 1.38)
        contrast = random.uniform(0.68, 1.38)
        m = t.mean(dim=(-2, -1), keepdim=True)
        t = ((t - m) * contrast + m) * brightness
        if random.random() < 0.65:
            gain = torch.tensor(
                [random.uniform(0.84, 1.16), random.uniform(0.90, 1.10), random.uniform(0.84, 1.16)],
                dtype=t.dtype,
            ).view(3, 1, 1)
            t = t * gain
        t = t.clamp(0.0, 1.0)
        if random.random() < 0.50:
            t = t.clamp_min(1e-6).pow(random.uniform(0.72, 1.38))
        if random.random() < 0.25:
            t = TF.gaussian_blur(t, kernel_size=[3, 3], sigma=[random.uniform(0.2, 1.0)])
        if random.random() < 0.35:
            bar = random.randint(20, 56)
            t[:, :bar, :] = 0.0
            t[:, -bar:, :] = 0.0
        mask_top_left(t)
        t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
        return {"image": t, "label": torch.tensor(int(self.rows[idx]["ccs_grade"]), dtype=torch.long)}


def opacity_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()
    preds = probs.argmax(1)
    m = multiclass_metrics(y_true.tolist(), preds.tolist(), OPACITY_NAMES)
    m["qwk"] = float(cohen_kappa_score(y_true, preds, weights="quadratic"))
    m["macro_roc_auc_ovr"] = float(roc_auc_score(np.eye(4)[y_true], probs, average="macro", multi_class="ovr"))
    return m


@torch.inference_mode()
def predict_logits(model: nn.Module, tensors_u8: list[torch.Tensor], device: torch.device, tta4: bool = False, batch_size: int = 32) -> np.ndarray:
    model.eval()
    def prep(t_u8: torch.Tensor, scale: float, flip: bool) -> torch.Tensor:
        t = t_u8.float().div_(255.0)
        if not math.isclose(scale, 1.0, abs_tol=1e-4):
            t = TF.affine(t, angle=0.0, translate=[0, 0], scale=scale, shear=[0.0, 0.0], interpolation=InterpolationMode.BILINEAR, fill=0.0)
        if flip:
            t = t.flip(-1)
        mask_top_left(t)
        return TF.normalize(t.clamp(0.0, 1.0), IMAGENET_MEAN, IMAGENET_STD)

    view_specs = [(1.0, False)] if not tta4 else [(1.0, False), (1.0, True), (0.90, False), (1.10, False)]
    all_logits = []
    use_amp = device.type == "cuda"
    for sc, fl in view_specs:
        xs = torch.stack([prep(t, sc, fl) for t in tensors_u8])
        out = []
        for s in range(0, len(xs), batch_size):
            xb = xs[s : s + batch_size].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out.append(model(xb).float().cpu())
        all_logits.append(torch.cat(out).numpy())
    return np.mean(all_logits, axis=0)


def train_fold(
    backbone: str,
    fold: int,
    seed: int,
    tr_rows: list[dict],
    va_tensors_u8: list[torch.Tensor],
    va_y: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> tuple[dict, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds = OpacityAugDataset(tr_rows, DEV_ROOT)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), generator=gen)

    counts = torch.bincount(torch.tensor([int(r["ccs_grade"]) for r in tr_rows]), minlength=4).float()
    cls_w = counts.pow(-0.65)
    cls_w = (cls_w / cls_w.mean()).to(device)

    model = OpacityNetV2Clean(backbone, pretrained=True, dropout=0.40).to(device)
    head_params = list(model.pool3.parameters()) + list(model.pool4.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": list(model.mid.parameters()), "lr": 2e-5, "weight_decay": 0.08},
        {"params": list(model.stage3.parameters()) + list(model.stage4.parameters()), "lr": 6e-5, "weight_decay": 0.08},
        {"params": head_params, "lr": 3e-4, "weight_decay": 0.05},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    levels = torch.arange(4, device=device, dtype=torch.float32)

    best_score = -1.0
    best_state = None
    best_ep = 0
    best_m = None
    stale = 0
    t0 = time.time()
    use_amp = device.type == "cuda"

    for ep in range(1, epochs + 1):
        model.train()
        model.frozen_stem.eval()
        losses = []
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x).float()
                ce = F.cross_entropy(logits, y, weight=cls_w, label_smoothing=0.06)
                expected = (torch.softmax(logits, dim=1) * levels).sum(1)
                ordinal = F.smooth_l1_loss(expected, y.float(), beta=0.5)
                loss = ce + 0.25 * ordinal
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        va_logits = predict_logits(model, va_tensors_u8, device, tta4=False)
        m = opacity_metrics(va_y, va_logits)
        score = 0.50 * m["balanced_accuracy"] + 0.35 * m["macro_f1"] + 0.15 * m["qwk"]
        if score > best_score + 1e-6:
            best_score = score
            best_ep = ep
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            best_m = m
            stale = 0
        else:
            stale += 1
        if ep % 5 == 0 or ep == best_ep or ep == epochs:
            print(
                f"[OP {backbone:13s} f{fold}] ep={ep:02d}/{epochs} loss={np.mean(losses):.4f} "
                f"bal_acc={m['balanced_accuracy']:.4f} f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if stale >= 10 and ep >= 18:
            break

    ckpt_path = CKPT_DIR / f"opacity_{backbone}_fold{fold}.pt"
    torch.save({"backbone": backbone, "fold": fold, "seed": seed, "best_epoch": best_ep, "best_metrics": best_m, "state_dict": best_state}, ckpt_path)
    meta = {
        "backbone": backbone, "fold": fold, "seed": seed, "best_epoch": best_ep,
        "val_bal_acc": best_m["balanced_accuracy"], "val_macro_f1": best_m["macro_f1"], "val_qwk": best_m["qwk"],
        "path": str(ckpt_path.relative_to(ROOT)), "sha256": sha256(ckpt_path),
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, meta


def fit_logit_prior_adjustment(logits: np.ndarray, y: np.ndarray, priors: np.ndarray) -> float:
    """1-parameter Menon et al. logit adjustment: logits - tau * log(prior), chosen on OOF for Balanced Accuracy."""
    log_p = np.log(np.clip(priors, 1e-6, 1.0))
    best_tau, best_score = 0.0, -1.0
    for tau in np.linspace(-0.5, 1.2, 69):
        adj = logits - tau * log_p[None, :]
        pred = adj.argmax(1)
        ba = balanced_accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro")
        score = 0.65 * ba + 0.35 * f1
        if score > best_score + 1e-9:
            best_score = score
            best_tau = float(tau)
    return best_tau


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    torch.autograd.set_multithreading_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Opacity v2 clean training device: {device}", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    holdout_rows = [r for r in rows if r["split"] == "val"]
    train_y = np.array([int(r["ccs_grade"]) for r in train_rows])
    holdout_y = np.array([int(r["ccs_grade"]) for r in holdout_rows])
    priors = np.bincount(train_y, minlength=4) / len(train_y)

    train_u8 = []
    for r in train_rows:
        with Image.open(DEV_ROOT / r["local_image_path"]) as im:
            train_u8.append(TF.pil_to_tensor(im.convert("RGB")))
    holdout_u8 = []
    for r in holdout_rows:
        with Image.open(DEV_ROOT / r["local_image_path"]) as im:
            holdout_u8.append(TF.pil_to_tensor(im.convert("RGB")))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261212)
    folds = list(skf.split(np.arange(len(train_rows)), train_y))

    backbones = ["convnext_tiny", "swin_v2_t"]
    oof_logits = {b: np.zeros((len(train_rows), 4), dtype=np.float64) for b in backbones}
    holdout_logits_list = {b: [] for b in backbones}
    members = []

    for b_idx, b in enumerate(backbones):
        for fold, (tr_idx, va_idx) in enumerate(folds):
            seed = 20261220 + b_idx * 100 + fold
            ckpt = CKPT_DIR / f"opacity_{b}_fold{fold}.pt"
            if ckpt.exists():
                saved = torch.load(ckpt, map_location="cpu", weights_only=False)
                state = saved["state_dict"]
                meta = {
                    "backbone": b, "fold": fold, "seed": seed, "best_epoch": saved["best_epoch"],
                    "val_bal_acc": saved["best_metrics"]["balanced_accuracy"],
                    "val_macro_f1": saved["best_metrics"]["macro_f1"],
                    "val_qwk": saved["best_metrics"]["qwk"],
                    "path": str(ckpt.relative_to(ROOT)), "sha256": sha256(ckpt),
                }
                print(f"Loaded existing {ckpt.name}", flush=True)
            else:
                tr_r = [train_rows[i] for i in tr_idx]
                va_u8 = [train_u8[i] for i in va_idx]
                state, meta = train_fold(b, fold, seed, tr_r, va_u8, train_y[va_idx], device, args.epochs, args.batch_size)
            members.append(meta)

            model = OpacityNetV2Clean(b, pretrained=False, dropout=0.40).to(device)
            model.load_state_dict(state, strict=True)
            va_u8 = [train_u8[i] for i in va_idx]
            oof_logits[b][va_idx] = predict_logits(model, va_u8, device, tta4=True)
            holdout_logits_list[b].append(predict_logits(model, holdout_u8, device, tta4=True))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Select blend weight & logit-adjustment tau strictly on 777 OOF
    best_cfg = None
    for w_cnx in (0.0, 0.35, 0.50, 0.65, 1.0):
        lg = w_cnx * oof_logits["convnext_tiny"] + (1.0 - w_cnx) * oof_logits["swin_v2_t"]
        raw_m = opacity_metrics(train_y, lg)
        # Nested OOF check for 1-parameter logit adjustment tau
        nested_adj = np.zeros_like(lg)
        for _, (tr_idx, va_idx) in enumerate(folds):
            t_f = fit_logit_prior_adjustment(lg[tr_idx], train_y[tr_idx], priors)
            nested_adj[va_idx] = lg[va_idx] - t_f * np.log(priors)[None, :]
        adj_m = opacity_metrics(train_y, nested_adj)
        use_adj = adj_m["balanced_accuracy"] > raw_m["balanced_accuracy"] + 0.002
        tau = fit_logit_prior_adjustment(lg, train_y, priors) if use_adj else 0.0
        final_m = adj_m if use_adj else raw_m
        score = 0.60 * final_m["balanced_accuracy"] + 0.40 * final_m["macro_f1"]
        print(
            f"OOF opacity w_cnx={w_cnx:.2f}: raw_bal={raw_m['balanced_accuracy']:.4f} "
            f"adj_bal={adj_m['balanced_accuracy']:.4f} use_adj={use_adj} tau={tau:.3f} f1={final_m['macro_f1']:.4f} qwk={final_m['qwk']:.4f}",
            flush=True,
        )
        if best_cfg is None or score > best_cfg["score"]:
            best_cfg = {"w_cnx": w_cnx, "w_swin": 1.0 - w_cnx, "use_adj": use_adj, "tau": tau, "oof_metrics": final_m, "score": score}

    # One-shot internal holdout evaluation (177 images)
    h_lg = best_cfg["w_cnx"] * np.mean(holdout_logits_list["convnext_tiny"], axis=0) + best_cfg["w_swin"] * np.mean(holdout_logits_list["swin_v2_t"], axis=0)
    if best_cfg["use_adj"]:
        h_lg = h_lg - best_cfg["tau"] * np.log(priors)[None, :]
    holdout_m = opacity_metrics(holdout_y, h_lg)
    print("\n=== OPACITY v2 CLEAN INTERNAL HOLDOUT (177) ===", flush=True)
    print(json.dumps(holdout_m, indent=2), flush=True)

    plan = {
        "schema_version": "ccs.opacity-v2-clean.frozen-plan",
        "external_data_accessed": False,
        "backbone_weights": {"convnext_tiny": best_cfg["w_cnx"], "swin_v2_t": best_cfg["w_swin"]},
        "use_tta4": True,
        "train_priors": priors.tolist(),
        "logit_adjustment": {"enabled": best_cfg["use_adj"], "tau": best_cfg["tau"]},
        "members": members,
        "oof_metrics_777": best_cfg["oof_metrics"],
        "internal_holdout_metrics_177": holdout_m,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_opacity_v2.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
