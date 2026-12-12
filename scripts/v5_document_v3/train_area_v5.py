#!/usr/bin/env python3
"""Area v5: Wide-Scale-Invariant (0.65x-1.25x zoom consistency) + Gray-World Normalized
+ Tail-Weighted Huber/MAE + 3-Backbone (ConvNeXt-Tiny + Swin-V2-T + DINOv2-ViT-B/14 last-4-blocks) 5-Fold CV.

Strictly zero external data/label access. Predicts dimensionless ratio A / WTW^2 via softplus (unbounded, no saturation),
never feeds WTW into the image network, then multiplies by WTW^2.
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
    mask = (t.max(dim=0).values > 0.03)
    if mask.sum() < 100:
        return t
    pix = t[:, mask]
    ch_mean = pix.mean(dim=1).clamp(min=0.05)
    gray_mean = ch_mean.mean()
    gain = 0.45 + 0.55 * (gray_mean / ch_mean).clamp(0.75, 1.35)
    return (t * gain.view(3, 1, 1)).clamp(0.0, 1.0)


def norm_tensor(t: torch.Tensor) -> torch.Tensor:
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def load_uint8_cache(paths: list[Path], size: int = 288) -> torch.Tensor:
    arr = np.empty((len(paths), 3, size, size), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.BICUBIC)
            arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)


def apply_isotropic_zoom(t: torch.Tensor, scale: float, dx_frac: float = 0.0, dy_frac: float = 0.0) -> torch.Tensor:
    """Isotropic zoom in/out with black padding (if scale < 1) or crop (if scale > 1).
    Preserves opening_pixels / WTW_pixels^2 EXACTLY!
    """
    _, H, W = t.shape
    if abs(scale - 1.0) < 1e-3 and abs(dx_frac) < 1e-3 and abs(dy_frac) < 1e-3:
        return t
    if scale < 1.0:
        nh = max(16, int(round(H * scale)))
        nw = max(16, int(round(W * scale)))
        resized = F.interpolate(t.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
        canvas = torch.zeros_like(t)
        max_top = H - nh
        max_left = W - nw
        top = int(np.clip(round(max_top * (0.5 + dy_frac)), 0, max_top))
        left = int(np.clip(round(max_left * (0.5 + dx_frac)), 0, max_left))
        canvas[:, top : top + nh, left : left + nw] = resized
        return canvas
    else:
        nh = max(16, int(round(H / scale)))
        nw = max(16, int(round(W / scale)))
        max_top = H - nh
        max_left = W - nw
        top = int(np.clip(round(max_top * (0.5 + dy_frac)), 0, max_top))
        left = int(np.clip(round(max_left * (0.5 + dx_frac)), 0, max_left))
        crop = t[:, top : top + nh, left : left + nw].contiguous()
        return F.interpolate(crop.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)


class AreaV5Dataset(Dataset):
    """Returns two differently zoomed views of the same eye so the network MUST learn scale-invariant opening/WTW^2."""

    def __init__(self, imgs_u8: torch.Tensor, areas: np.ndarray, wtws: np.ndarray, train: bool = True):
        self.imgs_u8 = imgs_u8
        self.areas = torch.tensor(areas, dtype=torch.float32)
        self.wtws = torch.tensor(wtws, dtype=torch.float32)
        self.train = train

    def __len__(self) -> int:
        return len(self.areas)

    def _aug_view(self, t: torch.Tensor, scale_range=(0.68, 1.18)) -> torch.Tensor:
        if random.random() < 0.5:
            t = t.flip(-1).contiguous()
        if random.random() < 0.35:
            t = t.flip(-2).contiguous()
        if random.random() < 0.25:
            t = t.transpose(-2, -1).contiguous()
        # Wide isotropic zoom (preserves opening_pixels / WTW_pixels^2!)
        sc = random.uniform(scale_range[0], scale_range[1])
        dx = random.uniform(-0.25, 0.25)
        dy = random.uniform(-0.25, 0.25)
        t = apply_isotropic_zoom(t, sc, dx, dy)
        # Cross-camera color/exposure jitter
        if random.random() < 0.85:
            rgb_gain = torch.tensor([random.uniform(0.84, 1.16) for _ in range(3)]).view(3, 1, 1)
            gamma = random.uniform(0.84, 1.20)
            t = (t * rgb_gain).clamp(0.0, 1.0).pow(gamma)
        t = gray_world_normalize(t)
        return norm_tensor(t)

    def __getitem__(self, idx: int):
        raw = self.imgs_u8[idx].float().div_(255.0)
        if self.train:
            v1 = self._aug_view(raw, scale_range=(0.66, 0.96))  # zoomed-out view (like external 3264x2448!)
            v2 = self._aug_view(raw, scale_range=(0.94, 1.22))  # normal / zoomed-in view
            return v1, v2, self.areas[idx], self.wtws[idx]
        else:
            t = gray_world_normalize(raw)
            return norm_tensor(t), self.areas[idx], self.wtws[idx]


class AreaV5Model(nn.Module):
    """Multi-scale spatial pooling (global mean + global rms + center-50% mean) -> softplus ratio A/WTW^2."""

    def __init__(self, backbone_name: str, dropout: float = 0.20):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "convnext_tiny":
            net = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.features = net.features
            dim = 768
            out_dim = dim * 3
        elif backbone_name == "swin_v2_t":
            net = tv_models.swin_v2_t(weights=tv_models.Swin_V2_T_Weights.IMAGENET1K_V1)
            self.features = net.features
            self.norm = net.norm
            self.permute = net.permute
            dim = 768
            out_dim = dim * 3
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
            out_dim = dim * 3
        else:
            raise ValueError(backbone_name)

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 1),
        )
        # Initialize bias near typical ratio 30 / 11.5^2 ≈ 0.227 -> softplus^-1(0.227) ≈ -1.37
        nn.init.constant_(self.head[-1].bias, -1.35)

    def _pool_spatial(self, fmap: torch.Tensor) -> torch.Tensor:
        # fmap: [B, C, H, W]
        g_mean = fmap.mean(dim=(-2, -1))
        g_rms = (fmap.pow(2).mean(dim=(-2, -1)) + 1e-6).sqrt()
        _, _, H, W = fmap.shape
        h0, h1 = H // 4, max(H // 4 + 1, (3 * H) // 4)
        w0, w1 = W // 4, max(W // 4 + 1, (3 * W) // 4)
        c_mean = fmap[:, :, h0:h1, w0:w1].contiguous().mean(dim=(-2, -1))
        return torch.cat([g_mean, g_rms, c_mean], dim=1)

    def forward_ratio(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            fmap = self.features(x)
            feat = self._pool_spatial(fmap)
        elif self.backbone_name == "swin_v2_t":
            if x.shape[-1] != 256:
                x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            h = self.features(x)
            h = self.norm(h)
            fmap = self.permute(h)
            feat = self._pool_spatial(fmap)
        else:
            if x.shape[-1] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            out = self.dino.forward_features(x)
            cls_tok = out["x_norm_clstoken"]
            patch = out["x_norm_patchtokens"]  # [B, 256, 768]
            B, N, C = patch.shape
            G = int(round(N ** 0.5))
            fmap = patch.transpose(1, 2).reshape(B, C, G, G)
            g_mean = fmap.mean(dim=(-2, -1))
            h0, h1 = G // 4, (3 * G) // 4
            c_mean = fmap[:, :, h0:h1, h0:h1].contiguous().mean(dim=(-2, -1))
            feat = torch.cat([cls_tok, g_mean, c_mean], dim=1)
        return F.softplus(self.head(feat).squeeze(-1), beta=2.0)


@torch.no_grad()
def predict_tta6(model: nn.Module, imgs_u8: torch.Tensor, wtws: np.ndarray, device: torch.device, bs: int = 32) -> np.ndarray:
    model.eval()
    n = len(imgs_u8)
    ratio_sum = np.zeros(n, dtype=np.float64)
    # 3 scales x 2 flips = 6 views (tests true scale invariance!)
    views = [
        (1.00, False), (1.00, True),
        (0.88, False), (0.88, True),
        (1.08, False), (1.08, True),
    ]
    for sc, hflip in views:
        preds = []
        for s in range(0, n, bs):
            xs = imgs_u8[s : s + bs].float().div_(255.0)
            b_list = []
            for j in range(xs.shape[0]):
                t = xs[j]
                if hflip:
                    t = t.flip(-1).contiguous()
                if abs(sc - 1.0) > 1e-3:
                    t = apply_isotropic_zoom(t, sc)
                t = gray_world_normalize(t)
                b_list.append(norm_tensor(t))
            xb = torch.stack(b_list).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                r = model.forward_ratio(xb)
            preds.append(r.float().cpu().numpy())
        ratio_sum += np.concatenate(preds)
    ratios = ratio_sum / len(views)
    return (ratios * (wtws ** 2)).astype(np.float32)


def eval_area(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    r2 = float(1.0 - np.sum(err ** 2) / max(np.sum((y_true - y_true.mean()) ** 2), 1e-8))
    le16_sens = float(((y_pred <= 16.0) & (y_true <= 16.0)).sum() / max((y_true <= 16.0).sum(), 1))
    le20_sens = float(((y_pred <= 20.0) & (y_true <= 20.0)).sum() / max((y_true <= 20.0).sum(), 1))
    return {
        "mse_mm4": mse, "rmse_mm2": rmse, "mae_mm2": mae, "signed_bias_mm2": bias, "r2": r2,
        "le16_sensitivity": le16_sens, "le20_sensitivity": le20_sens,
    }


def train_fold(
    backbone: str,
    fold: int,
    seed: int,
    tr_u8: torch.Tensor,
    tr_a: np.ndarray,
    tr_w: np.ndarray,
    va_u8: torch.Tensor,
    va_a: np.ndarray,
    va_w: np.ndarray,
    device: torch.device,
    epochs: int = 32,
    bs: int = 16,
) -> tuple[dict, np.ndarray, dict]:
    seed_everything(seed)
    model = AreaV5Model(backbone).to(device)
    ds = AreaV5Dataset(tr_u8, tr_a, tr_w, train=True)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=False, generator=gen)

    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    lr_bb = 2e-5 if backbone == "dinov2_vitb14" else 5e-5
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb, "weight_decay": 0.03},
        {"params": head_params, "lr": 4e-4, "weight_decay": 0.02},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_score = 1e9
    best_state = None
    best_pred = None
    best_meta = {}
    patience = 8
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for v1, v2, ab, wb in loader:
            v1 = v1.to(device)
            v2 = v2.to(device)
            ab = ab.to(device)
            wb = wb.to(device)
            w2 = wb * wb
            # Tail emphasis for clinical thresholds (A<=16: 3.0x, 16<A<=20: 2.0x, A>40: 1.5x)
            sw = torch.ones_like(ab)
            sw = torch.where(ab <= 20.0, torch.full_like(sw, 2.0), sw)
            sw = torch.where(ab <= 16.0, torch.full_like(sw, 3.0), sw)
            sw = torch.where(ab > 40.0, torch.full_like(sw, 1.5), sw)
            sw = sw / sw.mean()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                r1 = model.forward_ratio(v1)
                r2 = model.forward_ratio(v2)
                p1 = r1 * w2
                p2 = r2 * w2
                # Hybrid SmoothL1 (MAE-aligned) + MSE + strong Two-View Scale-Invariance Consistency
                l1 = 0.5 * (F.smooth_l1_loss(p1, ab, beta=1.5, reduction="none") + F.smooth_l1_loss(p2, ab, beta=1.5, reduction="none"))
                l2 = 0.5 * ((p1 - ab) ** 2 + (p2 - ab) ** 2)
                cons = F.smooth_l1_loss(p1, p2, beta=1.0, reduction="none")
                loss = (sw * (0.65 * l1 + 0.04 * l2) + 0.35 * cons).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        va_p = predict_tta6(model, va_u8, va_w, device, bs=16)
        m = eval_area(va_a, va_p)
        score = 0.55 * m["mae_mm2"] + 0.45 * m["rmse_mm2"]
        if score < best_score - 1e-3:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_pred = va_p
            best_meta = {"epoch": ep, **m}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and ep >= 14:
                break

    print(f"  [{backbone} f{fold}] ep={best_meta['epoch']} mae={best_meta['mae_mm2']:.3f} rmse={best_meta['rmse_mm2']:.3f} bias={best_meta['signed_bias_mm2']:+.3f} le20={best_meta['le20_sensitivity']:.2%}", flush=True)
    return best_state, best_pred, best_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("tmp/remote_training/ccs_reviewed_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ccs_area_v5_20261212"))
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--backbones", type=str, default="convnext_tiny,swin_v2_t,dinov2_vitb14")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Area v5 training on {device}", flush=True)

    rows = [json.loads(l) for l in (args.data_root / "manifest.jsonl").open()]
    tr_rows = [r for r in rows if r["split"] == "train"]
    ho_rows = [r for r in rows if r["split"] != "train"]

    tr_u8 = load_uint8_cache([args.data_root / r["local_image_path"] for r in tr_rows], size=288)
    ho_u8 = load_uint8_cache([args.data_root / r["local_image_path"] for r in ho_rows], size=288)
    tr_a = np.array([float(r["opening_area_mm2"]) for r in tr_rows], dtype=np.float32)
    ho_a = np.array([float(r["opening_area_mm2"]) for r in ho_rows], dtype=np.float32)
    tr_w = np.array([float(r["wtw_mm"]) for r in tr_rows], dtype=np.float32)
    ho_w = np.array([float(r["wtw_mm"]) for r in ho_rows], dtype=np.float32)

    # Stratify by area quantiles
    bins = np.digitize(tr_a, [16.0, 20.0, 28.0, 35.0, 42.0])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261212)
    folds = list(skf.split(np.zeros(len(tr_a)), bins))

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    oof_by_bb = {b: np.zeros(len(tr_a), dtype=np.float32) for b in backbones}
    ho_by_bb = {b: np.zeros(len(ho_a), dtype=np.float32) for b in backbones}
    members = []

    for bi, bb in enumerate(backbones):
        print(f"\n=== Backbone: {bb} ===", flush=True)
        for fi, (ti, vi) in enumerate(folds):
            seed = 2026500 + bi * 10 + fi
            ckpt = args.out_dir / f"area_v5_{bb}_f{fi}.pt"
            if ckpt.exists():
                ck = torch.load(ckpt, map_location="cpu", weights_only=False)
                state, meta = ck["state_dict"], ck["meta"]
                m = AreaV5Model(bb).to(device)
                m.load_state_dict(state)
                va_p = predict_tta6(m, tr_u8[vi], tr_w[vi], device, bs=16)
                ho_by_bb[bb] += predict_tta6(m, ho_u8, ho_w, device, bs=16) / 5.0
                del m
                torch.cuda.empty_cache()
                print(f"  [RESUME {bb} f{fi}] loaded {ckpt.name}", flush=True)
            else:
                state, va_p, meta = train_fold(bb, fi, seed, tr_u8[ti], tr_a[ti], tr_w[ti], tr_u8[vi], tr_a[vi], tr_w[vi], device, epochs=args.epochs, bs=10)
                torch.save({"backbone": bb, "fold": fi, "state_dict": state, "meta": meta}, ckpt)
                m = AreaV5Model(bb).to(device)
                m.load_state_dict(state)
                ho_by_bb[bb] += predict_tta6(m, ho_u8, ho_w, device, bs=16) / 5.0
                del m
                torch.cuda.empty_cache()
            oof_by_bb[bb][vi] = va_p
            members.append({"backbone": bb, "fold": fi, "checkpoint": ckpt.name, **meta})

        print(f"  [{bb} OOF 777]", json.dumps(eval_area(tr_a, oof_by_bb[bb])), flush=True)

    # Grid search ensemble weights strictly on 777 OOF (minimizing MAE + RMSE)
    if len(backbones) == 1:
        best_w = {backbones[0]: 1.0}
    else:
        best_w = None
        best_sc = 1e9
        import itertools
        steps = np.linspace(0.0, 1.0, 11)
        for comb in itertools.product(steps, repeat=len(backbones)):
            if abs(sum(comb) - 1.0) > 1e-4:
                continue
            p = sum(w * oof_by_bb[b] for w, b in zip(comb, backbones))
            m = eval_area(tr_a, p)
            sc = 0.55 * m["mae_mm2"] + 0.45 * m["rmse_mm2"]
            if sc < best_sc:
                best_sc = sc
                best_w = {b: round(float(w), 4) for w, b in zip(comb, backbones)}

    oof_ens = sum(best_w[b] * oof_by_bb[b] for b in backbones)
    ho_ens = sum(best_w[b] * ho_by_bb[b] for b in backbones)

    frozen = {
        "schema_version": "ccs.area-v5-wide-scale-grayworld.frozen",
        "external_data_accessed": False,
        "backbone_weights": best_w,
        "members": members,
        "oof_metrics_777": eval_area(tr_a, oof_ens),
        "internal_holdout_metrics_177": eval_area(ho_a, ho_ens),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "frozen_area_v5.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False))
    print("\n=== AREA V5 FROZEN SUMMARY ===", flush=True)
    print("Weights:", best_w, flush=True)
    print("OOF 777:", json.dumps(frozen["oof_metrics_777"], indent=2), flush=True)
    print("Holdout 177:", json.dumps(frozen["internal_holdout_metrics_177"], indent=2), flush=True)


if __name__ == "__main__":
    main()
