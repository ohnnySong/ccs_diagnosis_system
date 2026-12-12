#!/usr/bin/env python3
"""v4 Strict Zero-Leakage, Anti-Overfitting, De-Shrunk 5-Fold CV Pipeline (A100 GPU).

Fixes every bottleneck diagnosed in v3:
1. Full convergence: 80 epochs, batch_size=16 (32 effective two-view), patience=20,
   warmup EMA decay min(0.990, (1+step)/(10+step)).
2. Anti-overfitting diverse foundation backbones:
   - dinov2_vitb14 (blocks 0..7 frozen, blocks 8..11 fine-tuned)
   - convnext_tiny (early stem+stage0 frozen, drop_path=0.25)
   - swin_v2_t (early stem+stage0 frozen, drop_path=0.25)
3. De-shrinking / tail sensitivity:
   - Fold-train-only inverse-density tail sample weighting (A<=20 & A>40 upweighted)
   - Correlation/variance-preserving physical MSE + two-view scale-consistency + boundary BCE
   - Strictly nested-OOF verified optional post-hoc linear calibration (alpha * y_hat + beta)
4. Stronger cross-camera domain randomization:
   - Isotropic zoom, rotation, flips, letterbox bars, resolution downscale-upscale,
     radial illumination vignette, white-balance/gamma/brightness/contrast/blur.
5. Strict zero leakage:
   - 177 Holdout Val images are NEVER touched during training, early stopping,
     ensemble weighting, or calibration. Evaluated ONCE after freezing!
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
from sklearn.model_selection import StratifiedKFold
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models_v4 import ScaleInvariantAreaNetV4

DEV_ROOT = ROOT / "tmp/remote_training/ccs_reviewed_v1"
MANIFEST = DEV_ROOT / "manifest.jsonl"
OUT = ROOT / "outputs/ccs_area_optimization_v4_20261209"
CKPT_DIR = OUT / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TTA_SCALES = (0.85, 1.00, 1.15)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mask_top_left(tensor: torch.Tensor) -> torch.Tensor:
    h, w = tensor.shape[-2:]
    tensor[:, : round(h * 0.06), : round(w * 0.35)] = 0.0
    return tensor


def zoom_tensor(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    if math.isclose(scale, 1.0, abs_tol=1e-4):
        return tensor.clone()
    return TF.affine(
        tensor,
        angle=0.0,
        translate=[0, 0],
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    )


def normalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.clamp(0.0, 1.0)
    mask_top_left(t)
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


class CrossCameraTwoViewDataset(Dataset):
    """Pure-tensor two-view dataset with strong cross-camera optics & domain randomization."""

    def __init__(self, rows: list[dict], weights: np.ndarray, root: Path) -> None:
        self.rows = rows
        self.weights = weights.astype(np.float32)
        self.tensors: list[torch.Tensor] = []
        for row in rows:
            with Image.open(root / row["local_image_path"]) as im:
                self.tensors.append(TF.pil_to_tensor(im.convert("RGB")))  # uint8
        # Precompute normalized coordinate grid for smooth radial vignette
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 320),
            torch.linspace(-1.0, 1.0, 320),
            indexing="ij",
        )
        self.xx = xx
        self.yy = yy

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, base_u8: torch.Tensor, scale_range: tuple[float, float]) -> torch.Tensor:
        t = base_u8.float().div_(255.0)
        if random.random() < 0.5:
            t = t.flip(-1)
        if random.random() < 0.5:
            t = t.flip(-2)
        scale = random.uniform(*scale_range)
        angle = random.uniform(-25.0, 25.0)
        tx = int(round(random.uniform(-0.08, 0.08) * t.shape[-1]))
        ty = int(round(random.uniform(-0.08, 0.08) * t.shape[-2]))
        t = TF.affine(
            t,
            angle=angle,
            translate=[tx, ty],
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=0.0,
        )
        # Cross-camera sharpness/resolution simulation (downscale -> upscale)
        if random.random() < 0.30:
            ds = int(round(320 * random.uniform(0.45, 0.85)))
            t = F.interpolate(t.unsqueeze(0), size=(ds, ds), mode="bilinear", align_corners=False)
            t = F.interpolate(t, size=(320, 320), mode="bilinear", align_corners=False).squeeze(0)
        # Photometric + white-balance + gamma domain randomization
        brightness = random.uniform(0.65, 1.40)
        contrast = random.uniform(0.65, 1.40)
        mean_val = t.mean(dim=(-2, -1), keepdim=True)
        t = ((t - mean_val) * contrast + mean_val) * brightness
        if random.random() < 0.60:
            ch_gain = torch.tensor(
                [random.uniform(0.85, 1.15), random.uniform(0.90, 1.10), random.uniform(0.85, 1.15)],
                dtype=t.dtype,
            ).view(3, 1, 1)
            t = t * ch_gain
        # Off-axis slit-lamp illumination gradient / vignette
        if random.random() < 0.35:
            cx = random.uniform(-0.4, 0.4)
            cy = random.uniform(-0.4, 0.4)
            strength = random.uniform(0.15, 0.40)
            r2 = (self.xx - cx).square() + (self.yy - cy).square()
            vignette = (1.0 - strength * r2).clamp(0.55, 1.15).unsqueeze(0)
            t = t * vignette
        t = t.clamp(0.0, 1.0)
        if random.random() < 0.50:
            t = t.clamp_min(1e-6).pow(random.uniform(0.70, 1.40))
        if random.random() < 0.25:
            t = TF.gaussian_blur(t, kernel_size=[3, 3], sigma=[random.uniform(0.2, 1.1)])
        # Random aspect-ratio letterbox border simulation
        if random.random() < 0.40:
            bar = random.randint(18, 58)
            t[:, :bar, :] = 0.0
            t[:, -bar:, :] = 0.0
        return normalize_tensor(t)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        base = self.tensors[index]
        row = self.rows[index]
        return {
            "view1": self._augment(base, (0.65, 1.02)),
            "view2": self._augment(base, (0.95, 1.28)),
            "area": torch.tensor(float(row["opening_area_mm2"]), dtype=torch.float32),
            "wtw": torch.tensor(float(row["wtw_mm"]), dtype=torch.float32),
            "weight": torch.tensor(float(self.weights[index]), dtype=torch.float32),
        }


def compute_fold_tail_weights(areas: np.ndarray) -> np.ndarray:
    """Fold-train-only inverse-density tail weighting to counter regression-to-the-mean."""
    q25, q50, q75 = np.quantile(areas, [0.25, 0.50, 0.75])
    iqr = max(float(q75 - q25), 1.0)
    dist = np.abs(areas - q50) / iqr
    w = np.clip(1.0 + 1.1 * dist, 1.0, 2.8)
    # Extra emphasis on clinically critical A<=20 mm2
    w = np.where(areas <= 20.0, w * 1.35, w)
    w = np.where(areas <= 16.0, w * 1.25, w)
    return (w / np.mean(w)).astype(np.float32)


def pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px = pred - pred.mean()
    tx = target - target.mean()
    denom = (px.square().sum().sqrt() * tx.square().sum().sqrt()).clamp_min(1e-6)
    return 1.0 - (px * tx).sum() / denom


def compute_loss_v4(a1: torch.Tensor, a2: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    mse1 = (weight * (a1 - target).square()).mean() / 100.0
    mse2 = (weight * (a2 - target).square()).mean() / 100.0
    consistency = F.mse_loss(a1, a2) / 100.0
    corr = 0.5 * (pearson_corr_loss(a1, target) + pearson_corr_loss(a2, target))
    boundary = 0.0
    for pred in (a1, a2):
        for threshold in (16.0, 20.0):
            boundary = boundary + F.binary_cross_entropy_with_logits(
                (pred - threshold) / 2.0, (target > threshold).float()
            )
    boundary = boundary / 4.0
    return 0.5 * (mse1 + mse2) + 0.50 * consistency + 0.12 * corr + 0.03 * boundary


def regression_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - reference
    mse = float(np.mean(error ** 2))
    slope = float(np.polyfit(reference, prediction, 1)[0]) if len(reference) > 1 and np.std(reference) > 1e-9 else float("nan")
    return {
        "n": int(len(reference)),
        "mse_mm4": mse,
        "rmse_mm2": float(np.sqrt(mse)),
        "rmsd_mm2": float(np.sqrt(mse)),
        "mae_mm2": float(np.mean(np.abs(error))),
        "median_absolute_error_mm2": float(np.median(np.abs(error))),
        "signed_bias_mm2": float(np.mean(error)),
        "r_squared": float(1.0 - np.sum(error ** 2) / np.sum((reference - reference.mean()) ** 2)),
        "within_1_mm2": float(np.mean(np.abs(error) <= 1.0)),
        "within_2_mm2": float(np.mean(np.abs(error) <= 2.0)),
        "reference_mean_mm2": float(reference.mean()),
        "reference_std_mm2": float(reference.std()),
        "prediction_mean_mm2": float(prediction.mean()),
        "prediction_std_mm2": float(prediction.std()),
        "error_reference_correlation": float(np.corrcoef(error, reference)[0, 1]),
        "prediction_on_reference_slope": slope,
    }


def binary_metrics(reference: list[int], prediction: list[int]) -> dict[str, float | int]:
    matrix = [[0, 0], [0, 0]]
    for expected, observed in zip(reference, prediction):
        matrix[expected][observed] += 1
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(reference),
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
    }


def load_base_tensors(rows: list[dict], root: Path) -> list[torch.Tensor]:
    out = []
    for row in rows:
        with Image.open(root / row["local_image_path"]) as im:
            out.append(TF.pil_to_tensor(im.convert("RGB")).float().div_(255.0))
    return out


def build_stress_suites(base_tensors: list[torch.Tensor]) -> tuple[dict[str, list[torch.Tensor]], dict[str, torch.Tensor]]:
    def photo_shift(t: torch.Tensor) -> torch.Tensor:
        m = t.mean(dim=(-2, -1), keepdim=True)
        return (((t - m) * 1.30 + m) * 1.25).clamp(0.0, 1.0)

    suites = {
        "clean": lambda t: t,
        "zoom_out_0.78": lambda t: zoom_tensor(t, 0.78),
        "zoom_in_1.20": lambda t: zoom_tensor(t, 1.20),
        "photometric": photo_shift,
    }
    shifted_base: dict[str, list[torch.Tensor]] = {}
    tensors: dict[str, torch.Tensor] = {}
    for name, fn in suites.items():
        shifted = [fn(t) for t in base_tensors]
        shifted_base[name] = shifted
        tensors[name] = torch.stack([normalize_tensor(t.clone()) for t in shifted])
    return shifted_base, tensors


@torch.inference_mode()
def predict_tensor_batch(
    model: nn.Module,
    images: torch.Tensor,
    wtw: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    preds = []
    use_amp = device.type == "cuda"
    for start in range(0, len(images), batch_size):
        xb = images[start : start + batch_size].to(device, non_blocking=True)
        wb = wtw[start : start + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            p = model(xb, wb)
        preds.append(p.float().cpu())
    return torch.cat(preds).numpy()


@torch.inference_mode()
def predict_tta6(
    model: nn.Module,
    shifted_list: list[torch.Tensor],
    wtw: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    preds = []
    for scale in TTA_SCALES:
        scaled = [zoom_tensor(t, scale) for t in shifted_list]
        v_orig = torch.stack([normalize_tensor(t.clone()) for t in scaled])
        preds.append(predict_tensor_batch(model, v_orig, wtw, device, batch_size))
        v_flip = torch.stack([normalize_tensor(t.flip(-1).clone()) for t in scaled])
        preds.append(predict_tensor_batch(model, v_flip, wtw, device, batch_size))
    return np.mean(preds, axis=0)


class WarmupEMA:
    """EMA with warmup decay so weights never lag behind initialization in short runs."""

    def __init__(self, model: nn.Module, max_decay: float = 0.990) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.ema.requires_grad_(False)
        self.max_decay = max_decay
        self.step = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        decay = min(self.max_decay, (1.0 + self.step) / (10.0 + self.step))
        for p_ema, p_src in zip(self.ema.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p_src, alpha=1.0 - decay)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b_src)


def train_fold(
    backbone: str,
    fold: int,
    seed: int,
    fold_train_rows: list[dict],
    fold_val_tensors: dict[str, torch.Tensor],
    fold_val_area: np.ndarray,
    fold_val_wtw: torch.Tensor,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
) -> tuple[dict, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_areas = np.array([float(r["opening_area_mm2"]) for r in fold_train_rows])
    tail_weights = compute_fold_tail_weights(train_areas)
    dataset = CrossCameraTwoViewDataset(fold_train_rows, tail_weights, DEV_ROOT)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        generator=generator,
        drop_last=True,
    )

    model = ScaleInvariantAreaNetV4(backbone, pretrained=True, dropout=0.40).to(device)
    ema = WarmupEMA(model, max_decay=0.990)
    optimizer = torch.optim.AdamW(model.param_groups())

    warmup_epochs = 3
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"

    best_score = math.inf
    best_state = None
    best_epoch = 0
    best_suite = None
    stale = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        # Keep frozen BatchNorm/LayerNorm layers in eval mode if frozen
        if hasattr(model, "frozen_stem"):
            model.frozen_stem.eval()
        running_loss = []
        for batch in loader:
            v1 = batch["view1"].to(device, non_blocking=True)
            v2 = batch["view2"].to(device, non_blocking=True)
            y = batch["area"].to(device, non_blocking=True)
            w = batch["wtw"].to(device, non_blocking=True)
            sw = batch["weight"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            both_v = torch.cat((v1, v2), dim=0)
            both_w = torch.cat((w, w), dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                both_a = model(both_v, both_w)
                a1, a2 = both_a.chunk(2, dim=0)
                loss = compute_loss_v4(a1.float(), a2.float(), y, sw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ema.update(model)
            running_loss.append(float(loss.detach().cpu()))
        scheduler.step()

        # Evaluate EMA model on fold-val stress suites
        suite_rmse = {}
        for sname, xval in fold_val_tensors.items():
            pred = predict_tensor_batch(ema.ema, xval, fold_val_wtw, device)
            suite_rmse[sname] = float(np.sqrt(np.mean((pred - fold_val_area) ** 2)))
        robust_rmse = (
            0.40 * suite_rmse["clean"]
            + 0.30 * suite_rmse["zoom_out_0.78"]
            + 0.20 * suite_rmse["zoom_in_1.20"]
            + 0.10 * suite_rmse["photometric"]
        )
        if robust_rmse < best_score - 1e-5:
            best_score = robust_rmse
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in ema.ema.state_dict().items()})
            best_suite = dict(suite_rmse)
            stale = 0
        else:
            stale += 1

        if epoch % 10 == 0 or epoch == epochs or epoch == best_epoch:
            print(
                f"[{backbone:13s} f{fold}] ep={epoch:02d}/{epochs} loss={np.mean(running_loss):.4f} "
                f"robust={robust_rmse:.3f} (best={best_score:.3f}@{best_epoch}) "
                f"clean={suite_rmse['clean']:.3f} zout={suite_rmse['zoom_out_0.78']:.3f} "
                f"zin={suite_rmse['zoom_in_1.20']:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if stale >= patience and epoch >= 25:
            print(f"[{backbone:13s} f{fold}] early stop at ep={epoch} (best={best_score:.3f}@{best_epoch})", flush=True)
            break

    ckpt_path = CKPT_DIR / f"{backbone}_fold{fold}.pt"
    torch.save(
        {
            "backbone": backbone,
            "fold": fold,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_robust_rmse": best_score,
            "best_suite_rmse": best_suite,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    meta = {
        "backbone": backbone,
        "fold": fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_robust_rmse": best_score,
        "best_suite_rmse": best_suite,
        "path": str(ckpt_path.relative_to(ROOT)),
        "sha256": sha256(ckpt_path),
    }
    del model, ema, optimizer, loader
    torch.cuda.empty_cache()
    return best_state, meta


def optimize_simplex_weights(oof_by_backbone: dict[str, dict[str, np.ndarray]], y: np.ndarray) -> dict[str, float]:
    names = list(oof_by_backbone.keys())
    def obj(w: np.ndarray) -> float:
        score = 0.0
        for sname, sw in (("clean", 0.40), ("zoom_out_0.78", 0.30), ("zoom_in_1.20", 0.20), ("photometric", 0.10)):
            pred = sum(w[i] * oof_by_backbone[names[i]][sname] for i in range(len(names)))
            score += sw * float(np.sqrt(np.mean((pred - y) ** 2)))
        return score
    x0 = np.ones(len(names)) / len(names)
    res = minimize(
        obj,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)
    return {names[i]: float(w[i]) for i in range(len(names))}


def fit_linear_calibration(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit constrained de-shrinking calibration y ≈ alpha * pred + beta on OOF."""
    alpha, beta = np.polyfit(pred, y, 1)
    # Mild regularization toward identity if slope is extreme
    alpha = float(np.clip(alpha, 0.85, 1.35))
    beta = float(np.mean(y) - alpha * np.mean(pred))
    return alpha, beta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backbones", type=str, nargs="+", default=["dinov2_vitb14", "convnext_tiny", "swin_v2_t"])
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    holdout_rows = [r for r in rows if r["split"] == "val"]
    train_areas = np.array([float(r["opening_area_mm2"]) for r in train_rows], dtype=np.float64)
    train_wtw = torch.tensor([float(r["wtw_mm"]) for r in train_rows], dtype=torch.float32)

    # Stratified 5-fold on 777 train images (10 area quantiles)
    bins = np.quantile(train_areas, np.linspace(0, 1, 11))
    bins[0] -= 1e-6
    bins[-1] += 1e-6
    strata = np.digitize(train_areas, bins[1:-1])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261209)
    folds = list(skf.split(np.arange(len(train_rows)), strata))

    print("Preloading 777 train base tensors for fold-val & OOF evaluation...", flush=True)
    train_base = load_base_tensors(train_rows, DEV_ROOT)
    train_shifted, train_tensors = build_stress_suites(train_base)

    suites_list = ("clean", "zoom_out_0.78", "zoom_in_1.20", "photometric")
    oof_preds: dict[str, dict[str, np.ndarray]] = {
        b: {s: np.zeros(len(train_rows), dtype=np.float64) for s in suites_list}
        for b in args.backbones
    }
    insample_sum: dict[str, np.ndarray] = {b: np.zeros(len(train_rows), dtype=np.float64) for b in args.backbones}
    insample_cnt: dict[str, np.ndarray] = {b: np.zeros(len(train_rows), dtype=np.float64) for b in args.backbones}
    all_members: list[dict] = []

    for b_idx, backbone in enumerate(args.backbones):
        for fold, (tr_idx, va_idx) in enumerate(folds):
            seed = 20261210 + b_idx * 100 + fold
            ckpt_path = CKPT_DIR / f"{backbone}_fold{fold}.pt"
            if ckpt_path.exists():
                saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                state = saved["state_dict"]
                meta = {
                    "backbone": backbone,
                    "fold": fold,
                    "seed": seed,
                    "best_epoch": saved["best_epoch"],
                    "best_robust_rmse": saved["best_robust_rmse"],
                    "best_suite_rmse": saved["best_suite_rmse"],
                    "path": str(ckpt_path.relative_to(ROOT)),
                    "sha256": sha256(ckpt_path),
                }
                print(f"Loaded existing {ckpt_path.name} (robust={meta['best_robust_rmse']:.4f}@{meta['best_epoch']})", flush=True)
            else:
                fold_train_rows = [train_rows[i] for i in tr_idx]
                fold_val_tensors = {s: train_tensors[s][va_idx] for s in suites_list}
                fold_val_area = train_areas[va_idx]
                fold_val_wtw = train_wtw[va_idx]
                state, meta = train_fold(
                    backbone, fold, seed, fold_train_rows,
                    fold_val_tensors, fold_val_area, fold_val_wtw,
                    device, args.epochs, args.patience, args.batch_size,
                )
            all_members.append(meta)

            # Evaluate 6-view TTA on OOF (va_idx) and in-sample clean (tr_idx)
            model = ScaleInvariantAreaNetV4(backbone, pretrained=False, dropout=0.40).to(device)
            model.load_state_dict(state, strict=True)
            model.eval()
            for s in suites_list:
                va_shifted = [train_shifted[s][i] for i in va_idx]
                oof_preds[backbone][s][va_idx] = predict_tta6(model, va_shifted, train_wtw[va_idx], device)
            tr_shifted_clean = [train_shifted["clean"][i] for i in tr_idx]
            insample_sum[backbone][tr_idx] += predict_tta6(model, tr_shifted_clean, train_wtw[tr_idx], device)
            insample_cnt[backbone][tr_idx] += 1.0
            del model
            torch.cuda.empty_cache()

    # OOF summary per backbone & simplex-optimized ensemble (strictly on 777 OOF)
    oof_candidates = {}
    for b in args.backbones:
        oof_candidates[f"single_{b}"] = {b: 1.0}
    oof_candidates["equal_all"] = {b: 1.0 / len(args.backbones) for b in args.backbones}
    oof_candidates["simplex_optimized"] = optimize_simplex_weights(oof_preds, train_areas)

    cand_results = []
    for cname, weights in oof_candidates.items():
        s_metrics = {}
        for s in suites_list:
            pred = sum(w * oof_preds[b][s] for b, w in weights.items())
            s_metrics[s] = regression_metrics(train_areas, pred)
        robust = (
            0.40 * s_metrics["clean"]["rmse_mm2"]
            + 0.30 * s_metrics["zoom_out_0.78"]["rmse_mm2"]
            + 0.20 * s_metrics["zoom_in_1.20"]["rmse_mm2"]
            + 0.10 * s_metrics["photometric"]["rmse_mm2"]
        )
        clean_pred = sum(w * oof_preds[b]["clean"] for b, w in weights.items())
        le20 = binary_metrics([int(a <= 20.0) for a in train_areas], [int(a <= 20.0) for a in clean_pred])
        le16 = binary_metrics([int(a <= 16.0) for a in train_areas], [int(a <= 16.0) for a in clean_pred])
        cand_results.append({
            "name": cname,
            "weights": weights,
            "oof_robust_rmse": robust,
            "suites": s_metrics,
            "oof_area_le20": le20,
            "oof_area_le16": le16,
        })
        print(
            f"OOF {cname:22s}: robust={robust:.4f} clean={s_metrics['clean']['rmse_mm2']:.4f} "
            f"slope={s_metrics['clean']['prediction_on_reference_slope']:.3f} "
            f"le20_sens={le20['sensitivity']:.3f} le16_sens={le16['sensitivity']:.3f} w={weights}",
            flush=True,
        )

    best_cand = min(cand_results, key=lambda c: c["oof_robust_rmse"])
    sel_weights = best_cand["weights"]

    # Check nested-OOF post-hoc linear calibration strictly inside 777 OOF
    raw_oof_clean = sum(w * oof_preds[b]["clean"] for b, w in sel_weights.items())
    nested_cal_clean = np.zeros_like(raw_oof_clean)
    for _, (tr_idx, va_idx) in enumerate(folds):
        a_f, b_f = fit_linear_calibration(raw_oof_clean[tr_idx], train_areas[tr_idx])
        nested_cal_clean[va_idx] = np.clip(a_f * raw_oof_clean[va_idx] + b_f, 0.0, None)
    raw_oof_m = regression_metrics(train_areas, raw_oof_clean)
    cal_oof_m = regression_metrics(train_areas, nested_cal_clean)
    raw_le20 = binary_metrics([int(a <= 20.0) for a in train_areas], [int(a <= 20.0) for a in raw_oof_clean])
    cal_le20 = binary_metrics([int(a <= 20.0) for a in train_areas], [int(a <= 20.0) for a in nested_cal_clean])
    use_calibration = (cal_oof_m["rmse_mm2"] < raw_oof_m["rmse_mm2"] - 0.01) and (cal_le20["sensitivity"] >= raw_le20["sensitivity"])
    cal_alpha, cal_beta = fit_linear_calibration(raw_oof_clean, train_areas) if use_calibration else (1.0, 0.0)
    print(
        f"Nested-OOF calibration check: raw_rmse={raw_oof_m['rmse_mm2']:.4f} (slope={raw_oof_m['prediction_on_reference_slope']:.3f}, le20_sens={raw_le20['sensitivity']:.3f}) "
        f"vs cal_rmse={cal_oof_m['rmse_mm2']:.4f} (slope={cal_oof_m['prediction_on_reference_slope']:.3f}, le20_sens={cal_le20['sensitivity']:.3f}) "
        f"-> use_calibration={use_calibration} (alpha={cal_alpha:.4f}, beta={cal_beta:+.4f})",
        flush=True,
    )

    # Train in-sample metrics using frozen weights & calibration
    train_insample_pred = sum(w * (insample_sum[b] / insample_cnt[b]) for b, w in sel_weights.items())
    if use_calibration:
        train_insample_pred = np.clip(cal_alpha * train_insample_pred + cal_beta, 0.0, None)
    train_metrics = regression_metrics(train_areas, train_insample_pred)

    final_oof_suites = {}
    for s in suites_list:
        p = sum(w * oof_preds[b][s] for b, w in sel_weights.items())
        if use_calibration:
            p = np.clip(cal_alpha * p + cal_beta, 0.0, None)
        final_oof_suites[s] = regression_metrics(train_areas, p)

    # FREEZE plan BEFORE touching 177 holdout val!
    frozen_plan = {
        "schema_version": "ccs.area-v4.frozen-plan",
        "status": "frozen_before_holdout_and_external",
        "external_data_accessed": False,
        "selected_name": best_cand["name"],
        "backbone_weights": sel_weights,
        "use_tta6": True,
        "tta_scales": list(TTA_SCALES),
        "linear_calibration": {
            "enabled": use_calibration,
            "alpha": cal_alpha,
            "beta": cal_beta,
            "nested_oof_raw_rmse": raw_oof_m["rmse_mm2"],
            "nested_oof_cal_rmse": cal_oof_m["rmse_mm2"],
        },
        "members": all_members,
        "train_insample_clean": train_metrics,
        "oof_suites": final_oof_suites,
        "oof_candidates": cand_results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "frozen_plan_v4.json"
    plan_path.write_text(json.dumps(frozen_plan, ensure_ascii=False, indent=2) + "\n")
    print(f"FROZEN v4 plan written to {plan_path} (sha256={sha256(plan_path)})", flush=True)

    # ONE-SHOT evaluation on 177 internal Holdout Val (strictly after freezing!)
    print("\nRunning ONE-SHOT internal Holdout Val (177 images) evaluation...", flush=True)
    holdout_areas = np.array([float(r["opening_area_mm2"]) for r in holdout_rows], dtype=np.float64)
    holdout_wtw = torch.tensor([float(r["wtw_mm"]) for r in holdout_rows], dtype=torch.float32)
    holdout_base = load_base_tensors(holdout_rows, DEV_ROOT)
    holdout_shifted, _ = build_stress_suites(holdout_base)

    holdout_by_b: dict[str, dict[str, list[np.ndarray]]] = {
        b: {s: [] for s in suites_list} for b in sel_weights if sel_weights[b] > 0
    }
    for member in all_members:
        b = member["backbone"]
        if sel_weights.get(b, 0.0) <= 0:
            continue
        ckpt_path = ROOT / member["path"]
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = ScaleInvariantAreaNetV4(b, pretrained=False, dropout=0.40).to(device)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        for s in suites_list:
            holdout_by_b[b][s].append(predict_tta6(model, holdout_shifted[s], holdout_wtw, device))
        del model
        torch.cuda.empty_cache()

    holdout_suites = {}
    holdout_clean_pred = None
    for s in suites_list:
        p = sum(w * np.mean(holdout_by_b[b][s], axis=0) for b, w in sel_weights.items() if w > 0)
        if use_calibration:
            p = np.clip(cal_alpha * p + cal_beta, 0.0, None)
        holdout_suites[s] = regression_metrics(holdout_areas, p)
        if s == "clean":
            holdout_clean_pred = p

    assert holdout_clean_pred is not None
    holdout_le20 = binary_metrics([int(a <= 20.0) for a in holdout_areas], [int(a <= 20.0) for a in holdout_clean_pred])
    holdout_le16 = binary_metrics([int(a <= 16.0) for a in holdout_areas], [int(a <= 16.0) for a in holdout_clean_pred])

    # Band breakdown on holdout clean
    bands = []
    for label, lo, hi in (("A<=16", -1e9, 16.0), ("16<A<=20", 16.0, 20.0), ("20<A<=30", 20.0, 30.0), ("30<A<=40", 30.0, 40.0), ("A>40", 40.0, 1e9)):
        mask = (holdout_areas > lo) & (holdout_areas <= hi)
        if mask.sum() > 0:
            bands.append({"band": label, **regression_metrics(holdout_areas[mask], holdout_clean_pred[mask])})

    holdout_summary = {
        "schema_version": "ccs.area-v4.internal-holdout",
        "frozen_plan_sha256": sha256(plan_path),
        "train_insample_clean": train_metrics,
        "oof_suites": final_oof_suites,
        "holdout_suites": holdout_suites,
        "holdout_area_le20": holdout_le20,
        "holdout_area_le16": holdout_le16,
        "holdout_by_area_band": bands,
    }
    (OUT / "internal_holdout_v4.json").write_text(json.dumps(holdout_summary, ensure_ascii=False, indent=2) + "\n")
    print(
        f"\n=== V4 INTERNAL HOLDOUT (177) ===\n"
        f"Train RMSE={train_metrics['rmse_mm2']:.4f} | OOF RMSE={final_oof_suites['clean']['rmse_mm2']:.4f} | "
        f"Holdout clean MSE={holdout_suites['clean']['mse_mm4']:.4f}, RMSE={holdout_suites['clean']['rmse_mm2']:.4f}, "
        f"MAE={holdout_suites['clean']['mae_mm2']:.4f}, R2={holdout_suites['clean']['r_squared']:.4f}, "
        f"slope={holdout_suites['clean']['prediction_on_reference_slope']:.4f}\n"
        f"Shifts: zout={holdout_suites['zoom_out_0.78']['rmse_mm2']:.4f}, zin={holdout_suites['zoom_in_1.20']['rmse_mm2']:.4f}, photo={holdout_suites['photometric']['rmse_mm2']:.4f}\n"
        f"Thresholds: A<=20 sens={holdout_le20['sensitivity']:.3f} spec={holdout_le20['specificity']:.3f} | "
        f"A<=16 sens={holdout_le16['sensitivity']:.3f} spec={holdout_le16['specificity']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
