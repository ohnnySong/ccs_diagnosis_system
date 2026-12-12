#!/usr/bin/env python3
"""QC v4: Batch-Deconfounded Dual-View (Full Letterbox + Center High-Detail) + Native Optical Feature Fusion.

Strictly zero external data/label access. Runs WSL-safely on RTX 4070.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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


def load_uint8_cache(paths: list[Path], size: int = 256) -> torch.Tensor:
    arr = np.empty((len(paths), 3, size, size), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.BICUBIC)
            arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)


def norm_tensor(t: torch.Tensor) -> torch.Tensor:
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


class DualViewQCDataset(Dataset):
    """WSL-safe pure-tensor dataset. Note: NO blur augmentation so focus/sharpness remains a clean QC signal."""

    def __init__(self, full_u8: torch.Tensor, center_u8: torch.Tensor, opt_feats: np.ndarray, labels: np.ndarray, train: bool = True):
        self.full_u8 = full_u8
        self.center_u8 = center_u8
        self.opt_feats = torch.tensor(opt_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.train = train

    def __len__(self) -> int:
        return len(self.labels)

    def _aug_pair(self, f: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5:
            f = f.flip(-1).contiguous()
            c = c.flip(-1).contiguous()
        if random.random() < 0.25:
            f = f.flip(-2).contiguous()
            c = c.flip(-2).contiguous()
        # Consistent cross-camera color/white-balance & mild exposure shift (NOT extreme enough to ruin QC signal)
        if random.random() < 0.8:
            rgb_gain = torch.tensor([random.uniform(0.88, 1.12) for _ in range(3)]).view(3, 1, 1)
            gamma = random.uniform(0.88, 1.14)
            f = (f * rgb_gain).clamp(0.0, 1.0).pow(gamma)
            c = (c * rgb_gain).clamp(0.0, 1.0).pow(gamma)
        # Mild random crop/shift on each view
        if random.random() < 0.7:
            H, W = f.shape[-2], f.shape[-1]
            scale = random.uniform(0.90, 1.0)
            nh, nw = int(H * scale), int(W * scale)
            top = random.randint(0, H - nh)
            left = random.randint(0, W - nw)
            f = F.interpolate(f[:, top : top + nh, left : left + nw].contiguous().unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)
            c = F.interpolate(c[:, top : top + nh, left : left + nw].contiguous().unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)
        return norm_tensor(f.clamp(0.0, 1.0).contiguous()), norm_tensor(c.clamp(0.0, 1.0).contiguous())

    def __getitem__(self, idx: int):
        f = self.full_u8[idx].float().div_(255.0)
        c = self.center_u8[idx].float().div_(255.0)
        opt = self.opt_feats[idx]
        if self.train:
            f, c = self._aug_pair(f, c)
            opt = opt + torch.randn_like(opt) * 0.05
        else:
            f = norm_tensor(f)
            c = norm_tensor(c)
        return f, c, opt, self.labels[idx]


class DualViewQCModel(nn.Module):
    def __init__(self, backbone_name: str, opt_dim: int = 30, dropout: float = 0.25):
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
            self.dino = torch.hub.load(str(local_dino) if local_dino.exists() else "facebookresearch/dinov2", "dinov2_vitb14", source="local" if local_dino.exists() else "github")
            # Freeze early blocks, fine-tune last 4 blocks + norm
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

        self.opt_proj = nn.Sequential(
            nn.LayerNorm(opt_dim),
            nn.Linear(opt_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3 + 64),
            nn.Dropout(dropout),
            nn.Linear(dim * 3 + 64, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(192, 1),
        )

    def encode_one(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            h = self.features(x)
            h = h.mean(dim=(-2, -1))
            h = self.norm(h.unsqueeze(-1).unsqueeze(-1)).flatten(1)
            return h
        elif self.backbone_name == "swin_v2_t":
            h = self.features(x)
            h = self.norm(h)
            h = self.permute(h)
            return h.mean(dim=(-2, -1))
        else:
            # DINOv2 expects multiple of 14 -> 224x224
            if x.shape[-1] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return self.dino(x)

    def forward(self, x_full: torch.Tensor, x_center: torch.Tensor, opt: torch.Tensor) -> torch.Tensor:
        ef = self.encode_one(x_full)
        ec = self.encode_one(x_center)
        eo = self.opt_proj(opt)
        feat = torch.cat([ef, ec, (ef - ec).abs(), eo], dim=1)
        return self.head(feat).squeeze(-1)


@torch.no_grad()
def predict_tta4(model: nn.Module, full_u8: torch.Tensor, center_u8: torch.Tensor, opt_scaled: np.ndarray, device: torch.device, bs: int = 32) -> np.ndarray:
    model.eval()
    opt_t = torch.tensor(opt_scaled, dtype=torch.float32)
    n = len(full_u8)
    probs_sum = np.zeros(n, dtype=np.float64)
    logits_sum = np.zeros(n, dtype=np.float64)
    views = [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]
    for hflip, vflip in views:
        out_logits = []
        for s in range(0, n, bs):
            f = full_u8[s : s + bs].float().div_(255.0)
            c = center_u8[s : s + bs].float().div_(255.0)
            if hflip:
                f = f.flip(-1).contiguous()
                c = c.flip(-1).contiguous()
            if vflip:
                f = f.flip(-2).contiguous()
                c = c.flip(-2).contiguous()
            f = norm_tensor(f).to(device)
            c = norm_tensor(c).to(device)
            ob = opt_t[s : s + bs].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                lg = model(f, c, ob)
            out_logits.append(lg.float().cpu().numpy())
        lg_all = np.concatenate(out_logits)
        logits_sum += lg_all
        probs_sum += 1.0 / (1.0 + np.exp(-np.clip(lg_all, -20, 20)))
    return (probs_sum / len(views)).astype(np.float32), (logits_sum / len(views)).astype(np.float32)


def eval_qc_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = (prob >= thr).astype(int)
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tp = int(((y_true == 1) & (pred == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {
        "threshold": float(thr),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": float((tp + tn) / max(len(y_true), 1)),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "NA_sensitivity": float(sens),
        "gradable_specificity": float(spec),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "auprc": float(average_precision_score(y_true, prob)),
    }


def select_threshold_spec90(y_val: np.ndarray, prob_val: np.ndarray, target_spec: float = 0.90) -> float:
    """Strictly on dev val: maximize NA sensitivity subject to gradable specificity >= target_spec."""
    best_thr = 0.5
    best_sens = -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        pred = (prob_val >= thr).astype(int)
        tn = ((y_val == 0) & (pred == 0)).sum()
        fp = ((y_val == 0) & (pred == 1)).sum()
        tp = ((y_val == 1) & (pred == 1)).sum()
        fn = ((y_val == 1) & (pred == 0)).sum()
        spec = tn / max(tn + fp, 1)
        sens = tp / max(tp + fn, 1)
        if spec >= target_spec and sens > best_sens:
            best_sens = sens
            best_thr = float(thr)
    return best_thr


def train_one_model(
    backbone: str,
    seed: int,
    tr_full: torch.Tensor,
    tr_center: torch.Tensor,
    tr_opt: np.ndarray,
    tr_y: np.ndarray,
    tr_weights: np.ndarray,
    va_full: torch.Tensor,
    va_center: torch.Tensor,
    va_opt: np.ndarray,
    va_y: np.ndarray,
    va_mixed_mask: np.ndarray,
    device: torch.device,
    epochs: int = 24,
    bs: int = 16,
) -> tuple[dict, float, dict]:
    seed_everything(seed)
    model = DualViewQCModel(backbone, opt_dim=tr_opt.shape[1]).to(device)
    ds = DualViewQCDataset(tr_full, tr_center, tr_opt, tr_y, train=True)
    sampler = WeightedRandomSampler(weights=torch.tensor(tr_weights, dtype=torch.double), num_samples=len(tr_y), replacement=True)
    loader = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=0, pin_memory=False)

    head_params = list(model.opt_proj.parameters()) + list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    lr_bb = 1.5e-5 if backbone == "dinov2_vitb14" else 4e-5
    optimizer = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb, "weight_decay": 0.03},
        {"params": head_params, "lr": 3e-4, "weight_decay": 0.02},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_score = -1.0
    best_state = None
    best_meta = {}
    patience = 7
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for fb, cb, ob, yb in loader:
            fb = fb.to(device)
            cb = cb.to(device)
            ob = ob.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(fb, cb, ob)
                # Smooth BCE (label smoothing 0.04)
                y_smooth = yb * 0.96 + 0.02
                loss = F.binary_cross_entropy_with_logits(logits, y_smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.detach())
        scheduler.step()

        va_prob, _ = predict_tta4(model, va_full, va_center, va_opt, device, bs=16)
        auc_all = float(roc_auc_score(va_y, va_prob))
        auc_mix = float(roc_auc_score(va_y[va_mixed_mask], va_prob[va_mixed_mask]))
        print(f"    [{backbone} s={seed}] ep={ep}/{epochs} loss={tot_loss/len(loader):.4f} val_auc_all={auc_all:.4f} val_auc_mix={auc_mix:.4f}", flush=True)
        # Selection strictly on dev val (equal weight to full val AUC and deconfounded mixed-batch val AUC)
        score = 0.4 * auc_all + 0.6 * auc_mix
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_meta = {"epoch": ep, "val_auc_all": auc_all, "val_auc_mixed": auc_mix, "train_loss": tot_loss / len(loader)}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and ep >= 10:
                break

    print(f"  [{backbone} seed={seed}] best ep={best_meta['epoch']} val_auc_all={best_meta['val_auc_all']:.4f} val_auc_mixed={best_meta['val_auc_mixed']:.4f}", flush=True)
    return best_state, best_score, best_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("working_files/ccs_qc_v4"))
    parser.add_argument("--manifest", type=Path, default=Path("working_files/ccs_qc_v4/development_manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ccs_qc_v4_20261212"))
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--backbones", type=str, default="convnext_tiny,swin_v2_t,dinov2_vitb14")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"QC v4 training on {device}", flush=True)

    rows = [json.loads(l) for l in args.manifest.open()]
    opt_all = np.load(args.data_dir / "dev_optical_features.npy")
    opt_all = np.nan_to_num(opt_all, nan=0.0, posinf=0.0, neginf=0.0)

    tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va_idx = [i for i, r in enumerate(rows) if r["split"] == "val"]
    te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]

    y_all = np.array([int(r["quality_label"]) for r in rows], dtype=np.int64)
    src_all = np.array([r["source_batch"] for r in rows])

    # Fit StandardScaler strictly on train split
    scaler = StandardScaler()
    tr_opt = scaler.fit_transform(opt_all[tr_idx]).astype(np.float32)
    va_opt = scaler.transform(opt_all[va_idx]).astype(np.float32)
    te_opt = scaler.transform(opt_all[te_idx]).astype(np.float32)

    # Load dual-view uint8 caches (256x256 fits comfortably in RAM and runs fast on 8GB RTX 4070)
    full_paths = [args.data_dir / "dev_full_320" / f"{r['sample_id']}.jpg" for r in rows]
    center_paths = [args.data_dir / "dev_center_320" / f"{r['sample_id']}.jpg" for r in rows]
    print("Loading dual-view 256x256 uint8 caches...", flush=True)
    full_u8 = load_uint8_cache(full_paths, size=256)
    center_u8 = load_uint8_cache(center_paths, size=256)

    tr_full, tr_center, tr_y, tr_src = full_u8[tr_idx], center_u8[tr_idx], y_all[tr_idx], src_all[tr_idx]
    va_full, va_center, va_y, va_src = full_u8[va_idx], center_u8[va_idx], y_all[va_idx], src_all[va_idx]
    te_full, te_center, te_y, te_src = full_u8[te_idx], center_u8[te_idx], y_all[te_idx], src_all[te_idx]

    va_mixed_mask = np.isin(va_src, ["wf1", "wrq1", "wrq2"])
    te_mixed_mask = np.isin(te_src, ["wf1", "wrq1", "wrq2"])

    # Batch-deconfounded sampling weights:
    # 50% total sampling weight to NA (label=1), 50% to Gradable (label=0),
    # and within Gradable, downweight wm (which has 0% NA) to 0.25x so camera-batch shortcut is eliminated!
    tr_weights = np.ones(len(tr_y), dtype=np.float64)
    for i in range(len(tr_y)):
        if tr_y[i] == 1:
            tr_weights[i] = 1.0
        else:
            tr_weights[i] = 0.25 if tr_src[i] == "wm" else 1.0
    # Balance total NA weight == total Gradable weight (50/50 balanced prior for mixed clinical queues)
    na_sum = tr_weights[tr_y == 1].sum()
    gr_sum = tr_weights[tr_y == 0].sum()
    tr_weights[tr_y == 1] /= na_sum
    tr_weights[tr_y == 0] /= gr_sum

    # 1. Train pure native-resolution Optical HistGradientBoosting baseline strictly on train (zero libomp conflict)
    hgb = HistGradientBoostingClassifier(
        max_iter=250, max_depth=4, learning_rate=0.04, l2_regularization=2.0, random_state=20261212
    )
    hgb.fit(tr_opt, tr_y, sample_weight=tr_weights * len(tr_y))
    xgb_va_prob = hgb.predict_proba(va_opt)[:, 1]
    xgb_te_prob = hgb.predict_proba(te_opt)[:, 1]
    print(f"[Optical-only HGB] val_auc_all={roc_auc_score(va_y, xgb_va_prob):.4f}, val_auc_mixed={roc_auc_score(va_y[va_mixed_mask], xgb_va_prob[va_mixed_mask]):.4f}", flush=True)
    joblib.dump(hgb, args.out_dir / "optical_hgb.joblib")

    # 2. Train Dual-View Deep + Optical models across 3 distinct architectures x 2 seeds = 6 models
    selected_bbs = [b.strip() for b in args.backbones.split(",") if b.strip()]
    all_configs = [
        ("convnext_tiny", 202601),
        ("convnext_tiny", 202602),
        ("swin_v2_t", 202603),
        ("swin_v2_t", 202604),
        ("dinov2_vitb14", 202605),
        ("dinov2_vitb14", 202606),
    ]
    configs = [c for c in all_configs if c[0] in selected_bbs]
    va_probs_by_bb = {b: [] for b in selected_bbs}
    te_probs_by_bb = {b: [] for b in selected_bbs}
    members = []

    for bb, seed in configs:
        ckpt_path = args.out_dir / f"qc_v4_{bb}_s{seed}.pt"
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state, meta = ck["state_dict"], ck["meta"]
            print(f"  [RESUME {bb} seed={seed}] loaded {ckpt_path.name}", flush=True)
        else:
            state, score, meta = train_one_model(
                bb, seed, tr_full, tr_center, tr_opt, tr_y, tr_weights,
                va_full, va_center, va_opt, va_y, va_mixed_mask, device, epochs=args.epochs, bs=10,
            )
            torch.save({"backbone": bb, "seed": seed, "state_dict": state, "meta": meta}, ckpt_path)
        members.append({"backbone": bb, "seed": seed, "checkpoint": ckpt_path.name, **meta})

        m = DualViewQCModel(bb, opt_dim=tr_opt.shape[1]).to(device)
        m.load_state_dict(state)
        vp, _ = predict_tta4(m, va_full, va_center, va_opt, device, bs=16)
        tp, _ = predict_tta4(m, te_full, te_center, te_opt, device, bs=16)
        va_probs_by_bb[bb].append(vp)
        te_probs_by_bb[bb].append(tp)
        del m
        torch.cuda.empty_cache()

    # Mean per backbone
    va_bb = {k: np.mean(v, axis=0) for k, v in va_probs_by_bb.items()}
    te_bb = {k: np.mean(v, axis=0) for k, v in te_probs_by_bb.items()}
    va_bb["optical_xgb"] = xgb_va_prob
    te_bb["optical_xgb"] = xgb_te_prob

    # Grid search ensemble weights strictly on dev val (optimizing mixed-batch + all AUC)
    best_w = None
    best_auc = -1.0
    names = selected_bbs + ["optical_xgb"]
    import itertools
    grid_vals = [0.1, 0.2, 0.3, 0.4] if len(selected_bbs) > 1 else [0.7, 0.8, 0.85, 0.9, 1.0]
    xgb_vals = [0.0, 0.05, 0.1, 0.15, 0.2]
    for comb in itertools.product(*([grid_vals] * len(selected_bbs) + [xgb_vals])):
        s = sum(comb)
        if s <= 0:
            continue
        ws = [x / s for x in comb]
        p = sum(w * va_bb[n] for w, n in zip(ws, names))
        sc = 0.4 * roc_auc_score(va_y, p) + 0.6 * roc_auc_score(va_y[va_mixed_mask], p[va_mixed_mask])
        if sc > best_auc:
            best_auc = sc
            best_w = dict(zip(names, [round(x, 4) for x in ws]))

    va_ens = sum(best_w[n] * va_bb[n] for n in names)
    te_ens = sum(best_w[n] * te_bb[n] for n in names)

    # Select threshold strictly on mixed-source dev val targeting Gradable Specificity >= 0.90 (clinical goal)
    thr_spec90 = select_threshold_spec90(va_y[va_mixed_mask], va_ens[va_mixed_mask], target_spec=0.90)
    # Also compute Youden's J on mixed-source dev val for reference
    best_j, thr_youden = -1.0, 0.5
    for thr in np.linspace(0.05, 0.95, 181):
        m = eval_qc_metrics(va_y[va_mixed_mask], va_ens[va_mixed_mask], thr)
        if m["balanced_accuracy"] > best_j:
            best_j = m["balanced_accuracy"]
            thr_youden = float(thr)

    frozen = {
        "schema_version": "ccs.qc-v4-dualview-optical.frozen",
        "external_data_accessed": False,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "ensemble_weights": best_w,
        "threshold_spec90_mixed_val": thr_spec90,
        "threshold_youden_mixed_val": thr_youden,
        "selected_threshold": thr_spec90,
        "threshold_selection_rule": "Maximize NA sensitivity on deconfounded mixed-source dev val (wf1+wrq1+wrq2) subject to gradable specificity >= 0.90",
        "members": members,
        "val_all_metrics_spec90": eval_qc_metrics(va_y, va_ens, thr_spec90),
        "val_mixed_metrics_spec90": eval_qc_metrics(va_y[va_mixed_mask], va_ens[va_mixed_mask], thr_spec90),
        "test_all_metrics_spec90": eval_qc_metrics(te_y, te_ens, thr_spec90),
        "test_mixed_metrics_spec90": eval_qc_metrics(te_y[te_mixed_mask], te_ens[te_mixed_mask], thr_spec90),
        "test_all_metrics_youden": eval_qc_metrics(te_y, te_ens, thr_youden),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "frozen_qc_v4.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False))
    print("\n=== QC V4 FROZEN SUMMARY ===", flush=True)
    print("Weights:", best_w, "Selected thr (spec>=0.90 mixed val):", thr_spec90, "Youden thr:", thr_youden, flush=True)
    print("Test ALL (337):", json.dumps(frozen["test_all_metrics_spec90"], indent=2), flush=True)
    print("Test MIXED (no wm):", json.dumps(frozen["test_mixed_metrics_spec90"], indent=2), flush=True)


if __name__ == "__main__":
    main()
