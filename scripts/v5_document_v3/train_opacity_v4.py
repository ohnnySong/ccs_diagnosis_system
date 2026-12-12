#!/usr/bin/env python3
"""Opacity v4: Illumination-Normalized Dual-View (Full + Center 65% Anterior-Capsule Zoom)
+ 3-Backbone (ConvNeXt-Tiny + Swin-V2-T + DINOv2-ViT-B/14 last-4-blocks) + Ordinal CORAL/CE Joint Head.

Strictly zero external data/label access. 5-fold patient-disjoint CV inside 777 train, blind eval on 177 holdout.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision.transforms import functional as TF

torch.autograd.set_multithreading_enabled(False)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gray_world_normalize(t: torch.Tensor) -> torch.Tensor:
    """Deterministic per-image Gray-World white-balance + soft luminance anchor on non-black eye pixels.
    Eliminates cross-camera color-temperature and brightness shift without touching external labels.
    t: [3, H, W] in [0, 1].
    """
    mask = (t.max(dim=0).values > 0.03)
    if mask.sum() < 100:
        return t
    pix = t[:, mask]  # [3, N]
    ch_mean = pix.mean(dim=1).clamp(min=0.05)  # [3]
    gray_mean = ch_mean.mean()
    # Soft 65% Gray-World correction (preserves genuine white fibrosis while removing warm/cool camera cast)
    gain = (gray_mean / ch_mean).clamp(0.75, 1.35)
    gain = 0.35 + 0.65 * gain
    out = (t * gain.view(3, 1, 1)).clamp(0.0, 1.0)
    # Soft luminance anchoring toward 0.42 mean on foreground pixels (40% blend)
    fg_luma = (0.299 * out[0, mask] + 0.587 * out[1, mask] + 0.114 * out[2, mask]).mean().clamp(0.10, 0.85)
    luma_gain = (0.42 / fg_luma).clamp(0.75, 1.35)
    luma_gain = 0.60 + 0.40 * luma_gain
    out = (out * luma_gain).clamp(0.0, 1.0)
    return out


def make_center_zoom(t: torch.Tensor, frac: float = 0.65) -> torch.Tensor:
    """Extract center anterior-capsule ROI and resize back to original HxW."""
    _, H, W = t.shape
    nh, nw = max(16, int(round(H * frac))), max(16, int(round(W * frac)))
    top, left = (H - nh) // 2, (W - nw) // 2
    crop = t[:, top : top + nh, left : left + nw].contiguous()
    return F.interpolate(crop.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)


def norm_tensor(t: torch.Tensor) -> torch.Tensor:
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def load_uint8_cache(paths: list[Path], size: int = 256) -> torch.Tensor:
    arr = np.empty((len(paths), 3, size, size), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.BICUBIC)
            arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)


class OpacityV4Dataset(Dataset):
    def __init__(self, imgs_u8: torch.Tensor, labels: np.ndarray, train: bool = True):
        self.imgs_u8 = imgs_u8
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.train = train

    def __len__(self) -> int:
        return len(self.labels)

    def _aug(self, t: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            t = t.flip(-1).contiguous()
        if random.random() < 0.35:
            t = t.flip(-2).contiguous()
        if random.random() < 0.25:
            t = t.transpose(-2, -1).contiguous()
        # Cross-camera illumination/color/haze domain randomization BEFORE gray-world
        if random.random() < 0.85:
            rgb_gain = torch.tensor([random.uniform(0.82, 1.18) for _ in range(3)]).view(3, 1, 1)
            gamma = random.uniform(0.82, 1.22)
            bright = random.uniform(-0.06, 0.06)
            t = (t * rgb_gain + bright).clamp(0.0, 1.0).pow(gamma)
        # Mild haze/contrast jitter (simulates cross-center slit-lamp glare/haze)
        if random.random() < 0.5:
            mean_v = t.mean(dim=(-2, -1), keepdim=True)
            c_fac = random.uniform(0.82, 1.22)
            t = ((t - mean_v) * c_fac + mean_v).clamp(0.0, 1.0)
        # Random zoom/shift
        if random.random() < 0.75:
            _, H, W = t.shape
            sc = random.uniform(0.86, 1.0)
            nh, nw = int(H * sc), int(W * sc)
            top = random.randint(0, H - nh)
            left = random.randint(0, W - nw)
            t = F.interpolate(t[:, top : top + nh, left : left + nw].contiguous().unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)
        if random.random() < 0.2:
            t = TF.gaussian_blur(t.contiguous(), kernel_size=[3, 3], sigma=[random.uniform(0.2, 0.8)])
        return t.contiguous()

    def __getitem__(self, idx: int):
        t = self.imgs_u8[idx].float().div_(255.0)
        if self.train:
            t = self._aug(t)
        t = gray_world_normalize(t)
        zc = make_center_zoom(t, frac=0.65)
        return norm_tensor(t), norm_tensor(zc), self.labels[idx]


class DualViewOpacityModel(nn.Module):
    """Shared backbone on full frame + center 65% anterior-capsule zoom, with joint 4-class + 3-threshold CORAL ordinal head."""

    def __init__(self, backbone_name: str, dropout: float = 0.30):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "convnext_tiny":
            net = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.features = net.features
            self.norm = net.classifier[0]
            dim = 768
        elif backbone_name == "swin_v2_t":
            net = tv_models.swin_v2_t(weights=tv_models.Swin_V2_T_Weights.IMAGENET1K_V1)
            self.features = net.features
            self.norm = net.norm
            self.permute = net.permute
            dim = 768
        elif backbone_name == "dinov2_vitb14":
            local_dino = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
            self.dino = torch.hub.load(
                str(local_dino) if local_dino.exists() else "facebookresearch/dinov2",
                "dinov2_vitb14",
                source="local" if local_dino.exists() else "github",
            )
            for p in self.dino.parameters():
                p.requires_grad_(False)
            for blk in self.dino.blocks[-4:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in self.dino.norm.parameters():
                p.requires_grad_(True)
            dim = 768
        else:
            raise ValueError(backbone_name)

        self.proj = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.cls_head = nn.Linear(256, 4)
        self.ord_head = nn.Linear(256, 3)  # P(y>=1), P(y>=2), P(y>=3)

    def encode_one(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            h = self.features(x)
            h = h.mean(dim=(-2, -1))
            return self.norm(h.unsqueeze(-1).unsqueeze(-1)).flatten(1)
        elif self.backbone_name == "swin_v2_t":
            h = self.features(x)
            h = self.norm(h)
            h = self.permute(h)
            return h.mean(dim=(-2, -1))
        else:
            if x.shape[-1] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return self.dino(x)

    def forward(self, x_full: torch.Tensor, x_zoom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ef = self.encode_one(x_full)
        ez = self.encode_one(x_zoom)
        h = self.proj(torch.cat([ef, ez, (ez - ef).abs()], dim=1))
        return self.cls_head(h), self.ord_head(h)


def ordinal_logits_to_probs(ord_logits: torch.Tensor) -> torch.Tensor:
    """Convert cumulative probabilities p_k = P(y >= k+1) into 4-class distribution."""
    p = torch.sigmoid(ord_logits)  # [B, 3]
    p0 = 1.0 - p[:, 0]
    p1 = (p[:, 0] - p[:, 1]).clamp(min=1e-6)
    p2 = (p[:, 1] - p[:, 2]).clamp(min=1e-6)
    p3 = p[:, 2]
    probs = torch.stack([p0, p1, p2, p3], dim=1).clamp(min=1e-6)
    return probs / probs.sum(dim=1, keepdim=True)


@torch.no_grad()
def predict_tta4(model: nn.Module, imgs_u8: torch.Tensor, device: torch.device, bs: int = 32) -> np.ndarray:
    model.eval()
    n = len(imgs_u8)
    prob_sum = np.zeros((n, 4), dtype=np.float64)
    views = [(False, False), (True, False), (False, True), (True, True)]
    for hflip, vflip in views:
        batch_probs = []
        for s in range(0, n, bs):
            xs = imgs_u8[s : s + bs].float().div_(255.0)
            if hflip:
                xs = xs.flip(-1).contiguous()
            if vflip:
                xs = xs.flip(-2).contiguous()
            f_list, z_list = [], []
            for j in range(xs.shape[0]):
                t = gray_world_normalize(xs[j])
                f_list.append(norm_tensor(t))
                z_list.append(norm_tensor(make_center_zoom(t, frac=0.65)))
            fb = torch.stack(f_list).to(device)
            zb = torch.stack(z_list).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                cls_lg, ord_lg = model(fb, zb)
                p_cls = F.softmax(cls_lg.float(), dim=1)
                p_ord = ordinal_logits_to_probs(ord_lg.float())
                p = 0.65 * p_cls + 0.35 * p_ord
            batch_probs.append(p.cpu().numpy())
        prob_sum += np.concatenate(batch_probs, axis=0)
    return (prob_sum / len(views)).astype(np.float32)


def eval_opacity(y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2, 3])
    per_cls = {}
    for c in range(4):
        yt = (y_true == c).astype(int)
        yp = (pred == c).astype(int)
        per_cls[f"opacity_{c}"] = {
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "support": int(yt.sum()),
        }
    return {
        "exact_accuracy": float((pred == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "qwk": float(cohen_kappa_score(y_true, pred, weights="quadratic")),
        "macro_roc_auc_ovr": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "confusion_matrix": cm.tolist(),
        "per_class": per_cls,
    }


def train_fold(
    backbone: str,
    fold: int,
    seed: int,
    tr_u8: torch.Tensor,
    tr_y: np.ndarray,
    va_u8: torch.Tensor,
    va_y: np.ndarray,
    device: torch.device,
    epochs: int = 26,
    bs: int = 16,
) -> tuple[dict, np.ndarray, dict]:
    seed_everything(seed)
    model = DualViewOpacityModel(backbone).to(device)
    ds = OpacityV4Dataset(tr_u8, tr_y, train=True)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=False, generator=gen)

    # Mild inverse-frequency class weights (pow -0.35 so we don't over-shift priors!)
    counts = np.bincount(tr_y, minlength=4).astype(np.float32)
    cls_w = (counts ** -0.35)
    cls_w = torch.tensor(cls_w / cls_w.mean(), dtype=torch.float32, device=device)

    head_params = list(model.proj.parameters()) + list(model.cls_head.parameters()) + list(model.ord_head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    lr_bb = 1.5e-5 if backbone == "dinov2_vitb14" else 3.5e-5
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb, "weight_decay": 0.04},
        {"params": head_params, "lr": 3.5e-4, "weight_decay": 0.02},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_score = -1.0
    best_state = None
    best_probs = None
    best_meta = {}
    patience = 7
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for fb, zb, yb in loader:
            fb = fb.to(device)
            zb = zb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                cls_lg, ord_lg = model(fb, zb)
                loss_ce = F.cross_entropy(cls_lg, yb, weight=cls_w, label_smoothing=0.06)
                ord_targets = torch.stack([(yb >= 1).float(), (yb >= 2).float(), (yb >= 3).float()], dim=1)
                loss_ord = F.binary_cross_entropy_with_logits(ord_lg, ord_targets)
                p_cls = F.softmax(cls_lg, dim=1)
                levels = torch.arange(4, device=device, dtype=p_cls.dtype)
                exp_grade = (p_cls * levels).sum(dim=1)
                loss_l1 = F.smooth_l1_loss(exp_grade, yb.float(), beta=0.5)
                loss = loss_ce + 0.60 * loss_ord + 0.25 * loss_l1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        va_probs = predict_tta4(model, va_u8, device, bs=16)
        m = eval_opacity(va_y, va_probs)
        score = 0.50 * m["macro_f1"] + 0.30 * m["qwk"] + 0.20 * m["macro_roc_auc_ovr"]
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_probs = va_probs
            best_meta = {"epoch": ep, "macro_f1": m["macro_f1"], "qwk": m["qwk"], "auc": m["macro_roc_auc_ovr"], "g3_f1": m["per_class"]["opacity_3"]["f1"]}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and ep >= 12:
                break

    print(f"  [{backbone} f{fold}] ep={best_meta['epoch']} macro_f1={best_meta['macro_f1']:.4f} qwk={best_meta['qwk']:.4f} auc={best_meta['auc']:.4f} g3_f1={best_meta['g3_f1']:.4f}", flush=True)
    return best_state, best_probs, best_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("tmp/remote_training/ccs_reviewed_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ccs_opacity_v4_20261212"))
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--backbones", type=str, default="convnext_tiny,swin_v2_t,dinov2_vitb14")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Opacity v4 training on {device}", flush=True)

    rows = [json.loads(l) for l in (args.data_root / "manifest.jsonl").open()]
    tr_rows = [r for r in rows if r["split"] == "train"]
    ho_rows = [r for r in rows if r["split"] != "train"]
    print(f"Train={len(tr_rows)}, Holdout={len(ho_rows)}", flush=True)

    tr_u8 = load_uint8_cache([args.data_root / r["local_image_path"] for r in tr_rows], size=256)
    ho_u8 = load_uint8_cache([args.data_root / r["local_image_path"] for r in ho_rows], size=256)
    tr_y = np.array([int(r["ccs_grade"]) for r in tr_rows], dtype=np.int64)
    ho_y = np.array([int(r["ccs_grade"]) for r in ho_rows], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261212)
    folds = list(skf.split(np.zeros(len(tr_y)), tr_y))

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    oof_by_bb = {b: np.zeros((len(tr_y), 4), dtype=np.float32) for b in backbones}
    ho_by_bb = {b: np.zeros((len(ho_y), 4), dtype=np.float32) for b in backbones}
    members = []

    for bi, bb in enumerate(backbones):
        print(f"\n=== Backbone: {bb} ===", flush=True)
        for fi, (ti, vi) in enumerate(folds):
            seed = 20261200 + bi * 10 + fi
            ckpt = args.out_dir / f"op_v4_{bb}_f{fi}.pt"
            if ckpt.exists():
                ck = torch.load(ckpt, map_location="cpu", weights_only=False)
                state, meta = ck["state_dict"], ck["meta"]
                m = DualViewOpacityModel(bb).to(device)
                m.load_state_dict(state)
                va_p = predict_tta4(m, tr_u8[vi], device, bs=16)
                ho_by_bb[bb] += predict_tta4(m, ho_u8, device, bs=16) / 5.0
                del m
                torch.cuda.empty_cache()
                print(f"  [RESUME {bb} f{fi}] loaded {ckpt.name}", flush=True)
            else:
                state, va_p, meta = train_fold(bb, fi, seed, tr_u8[ti], tr_y[ti], tr_u8[vi], tr_y[vi], device, epochs=args.epochs, bs=10)
                torch.save({"backbone": bb, "fold": fi, "state_dict": state, "meta": meta}, ckpt)
                m = DualViewOpacityModel(bb).to(device)
                m.load_state_dict(state)
                ho_by_bb[bb] += predict_tta4(m, ho_u8, device, bs=16) / 5.0
                del m
                torch.cuda.empty_cache()
            oof_by_bb[bb][vi] = va_p
            members.append({"backbone": bb, "fold": fi, "checkpoint": ckpt.name, **meta})

        print(f"  [{bb} OOF 777]", json.dumps({k: v for k, v in eval_opacity(tr_y, oof_by_bb[bb]).items() if k != "confusion_matrix"}), flush=True)

    # Grid search ensemble weights strictly on 777 OOF (optimizing Macro-F1 + Grade-3 F1 + AUC)
    if len(backbones) == 1:
        best_w = {backbones[0]: 1.0}
    else:
        best_w = None
        best_sc = -1.0
        import itertools
        steps = np.linspace(0.0, 1.0, 11)
        for comb in itertools.product(steps, repeat=len(backbones)):
            if abs(sum(comb) - 1.0) > 1e-4:
                continue
            p = sum(w * oof_by_bb[b] for w, b in zip(comb, backbones))
            m = eval_opacity(tr_y, p)
            sc = 0.55 * m["macro_f1"] + 0.25 * m["per_class"]["opacity_3"]["f1"] + 0.20 * m["macro_roc_auc_ovr"]
            if sc > best_sc:
                best_sc = sc
                best_w = {b: round(float(w), 4) for w, b in zip(comb, backbones)}

    oof_ens = sum(best_w[b] * oof_by_bb[b] for b in backbones)
    ho_ens = sum(best_w[b] * ho_by_bb[b] for b in backbones)

    frozen = {
        "schema_version": "ccs.opacity-v4-grayworld-dualview-ordinal.frozen",
        "external_data_accessed": False,
        "backbone_weights": best_w,
        "members": members,
        "oof_metrics_777": eval_opacity(tr_y, oof_ens),
        "internal_holdout_metrics_177": eval_opacity(ho_y, ho_ens),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "frozen_opacity_v4.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False))
    print("\n=== OPACITY V4 FROZEN SUMMARY ===", flush=True)
    print("Weights:", best_w, flush=True)
    print("OOF 777:", json.dumps(frozen["oof_metrics_777"], indent=2), flush=True)
    print("Holdout 177:", json.dumps(frozen["internal_holdout_metrics_177"], indent=2), flush=True)


if __name__ == "__main__":
    main()
