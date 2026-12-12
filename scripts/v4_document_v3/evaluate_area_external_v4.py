#!/usr/bin/env python3
"""One-shot external evaluation of the frozen v4 5-fold multi-architecture CCS area ensemble."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ccs_model.ccs_rules_v3 import area_stratum, final_ccs
from ccs_model.metrics_v4 import multiclass_metrics
from models_v4 import ScaleInvariantAreaNetV4

BASELINE_DIR = ROOT / "outputs/ccs_external_validation_20261130/document_v3_four_class"
DATA_ROOT = ROOT / "tmp/external_val_20261130"
OUT = ROOT / "outputs/ccs_area_optimization_v4_20261209"
PLAN_PATH = OUT / "frozen_plan_v4.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CCS_NAMES = ("negative", "mild_positive", "severe_positive")
AREA_NAMES = ("area_gt20", "area_16_to_20", "area_le16")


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


def load_external_base_tensors(frame: pd.DataFrame) -> list[torch.Tensor]:
    runner_path = BASELINE_DIR / "run_document_v3_external.py"
    spec = importlib.util.spec_from_file_location("document_v3_runner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    inventory, _ = runner.parse_inventory(DATA_ROOT)
    if [row["sample_id"] for row in inventory] != frame["sample_id"].tolist():
        raise AssertionError("External inventory order differs from locked predictions.csv")
    tensors = []
    for row in inventory:
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((320, 320), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (320, 320))
        canvas.paste(image, ((320 - image.width) // 2, (320 - image.height) // 2))
        tensors.append(TF.pil_to_tensor(canvas).float().div_(255.0))
    return tensors


@torch.inference_mode()
def predict_frozen_v4(plan: dict, base_tensors: list[torch.Tensor], wtw: torch.Tensor, device: torch.device) -> np.ndarray:
    weights: dict[str, float] = plan["backbone_weights"]
    use_tta = bool(plan["use_tta6"])
    tta_scales = plan["tta_scales"] if use_tta else [1.0]

    views: list[torch.Tensor] = []
    for scale in tta_scales:
        scaled = [zoom_tensor(t, float(scale)) for t in base_tensors]
        views.append(torch.stack([normalize_tensor(t.clone()) for t in scaled]))
        if use_tta:
            views.append(torch.stack([normalize_tensor(t.flip(-1).clone()) for t in scaled]))

    by_backbone: dict[str, list[np.ndarray]] = {b: [] for b in weights if weights[b] > 0}
    for member in plan["members"]:
        backbone = member["backbone"]
        if backbone not in by_backbone:
            continue
        ckpt_path = ROOT / member["path"]
        if sha256(ckpt_path) != member["sha256"]:
            raise AssertionError(f"SHA-256 mismatch: {ckpt_path}")
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = ScaleInvariantAreaNetV4(backbone, pretrained=False, dropout=0.40).to(device)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        view_preds = []
        for v in views:
            preds = []
            for start in range(0, len(v), 32):
                xb = v[start : start + 32].to(device)
                wb = wtw[start : start + 32].to(device)
                preds.append(model(xb, wb).float().cpu())
            view_preds.append(torch.cat(preds).numpy())
        by_backbone[backbone].append(np.mean(view_preds, axis=0))
        print(f"Predicted with {ckpt_path.name} ({len(views)} views)", flush=True)

    final_pred = np.zeros(len(base_tensors), dtype=np.float64)
    for backbone, w in weights.items():
        if w <= 0:
            continue
        final_pred += float(w) * np.mean(by_backbone[backbone], axis=0)

    cal = plan["linear_calibration"]
    if cal["enabled"]:
        final_pred = np.clip(float(cal["alpha"]) * final_pred + float(cal["beta"]), 0.0, None)
    return final_pred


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
        "prediction_mean_mm2": float(prediction.mean()),
        "prediction_std_mm2": float(prediction.std()),
        "error_reference_correlation": float(np.corrcoef(error, reference)[0, 1]),
        "prediction_on_reference_slope": slope,
    }


def binary_metrics(reference: list[int], prediction: list[int]) -> dict[str, float | int | None]:
    matrix = [[0, 0], [0, 0]]
    for expected, observed in zip(reference, prediction):
        matrix[expected][observed] += 1
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else None
    npv = tn / (tn + fn) if tn + fn else None
    return {
        "confusion_matrix": matrix,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(reference),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision_ppv": precision,
        "npv": npv,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "balanced_accuracy": (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None,
    }


def evaluate(reference: np.ndarray, prediction: np.ndarray, opacity_ref: np.ndarray, opacity_pred: np.ndarray) -> dict:
    final_ref = [final_ccs(int(o), float(a)) for o, a in zip(opacity_ref, reference)]
    final_pred = [final_ccs(int(o), float(a)) for o, a in zip(opacity_pred, prediction)]
    area_ref_class = [area_stratum(float(a)) for a in reference]
    area_pred_class = [area_stratum(float(a)) for a in prediction]
    positive_ref = [int(value > 0) for value in final_ref]
    positive_pred = [int(value > 0) for value in final_pred]
    return {
        "area": regression_metrics(reference, prediction),
        "area_stratification_20_16": multiclass_metrics(area_ref_class, area_pred_class, AREA_NAMES),
        "area_le20": binary_metrics([int(a <= 20) for a in reference], [int(a <= 20) for a in prediction]),
        "area_le16": binary_metrics([int(a <= 16) for a in reference], [int(a <= 16) for a in prediction]),
        "final_ccs": multiclass_metrics(final_ref, final_pred, CCS_NAMES),
        "ccs_positive": binary_metrics(positive_ref, positive_pred),
    }


def paired_bootstrap(frame: pd.DataFrame, repetitions: int = 2000, seed: int = 20261209) -> dict:
    groups = sorted(frame["patient_group_id"].unique())
    members = {group: np.flatnonzero(frame["patient_group_id"].to_numpy() == group) for group in groups}
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    y = frame["area_mm2"].to_numpy(float)
    baseline = frame["baseline_area_mm2"].to_numpy(float)
    candidate = frame["candidate_area_mm2"].to_numpy(float)
    opacity_ref = frame["source_grade"].to_numpy(int)
    opacity_pred = frame["pred_opacity"].to_numpy(int)
    for _ in range(repetitions):
        drawn = rng.choice(groups, size=len(groups), replace=True)
        index = np.concatenate([members[str(group)] for group in drawn])
        b = evaluate(y[index], baseline[index], opacity_ref[index], opacity_pred[index])
        c = evaluate(y[index], candidate[index], opacity_ref[index], opacity_pred[index])
        for key in ("mse_mm4", "rmse_mm2", "mae_mm2", "signed_bias_mm2"):
            samples.setdefault(f"delta.area.{key}", []).append(c["area"][key] - b["area"][key])
    intervals = {
        key: {
            "lower": float(np.percentile(values, 2.5)),
            "upper": float(np.percentile(values, 97.5)),
            "valid_replicates": len(values),
        }
        for key, values in samples.items()
    }
    return {
        "method": "paired patient-group nonparametric bootstrap; v4 minus baseline",
        "repetitions": repetitions,
        "seed": seed,
        "patient_group_count": len(groups),
        "intervals": intervals,
    }


def main() -> None:
    plan = json.loads(PLAN_PATH.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"External v4 evaluation device: {device}", flush=True)

    frame = pd.read_csv(BASELINE_DIR / "predictions.csv")
    base_tensors = load_external_base_tensors(frame)
    wtw = torch.tensor(frame["wtw_mm"].to_numpy(float), dtype=torch.float32)

    candidate = predict_frozen_v4(plan, base_tensors, wtw, device)
    baseline = frame["pred_area_mm2"].to_numpy(float)
    reference = frame["area_mm2"].to_numpy(float)
    opacity_ref = frame["source_grade"].to_numpy(int)
    opacity_pred = frame["pred_opacity"].to_numpy(int)

    frame = frame.rename(columns={"pred_area_mm2": "baseline_area_mm2"})
    frame["candidate_area_mm2"] = candidate
    frame["baseline_error_mm2"] = baseline - reference
    frame["candidate_error_mm2"] = candidate - reference
    frame["baseline_ccs"] = [final_ccs(int(o), float(a)) for o, a in zip(opacity_pred, baseline)]
    frame["candidate_ccs"] = [final_ccs(int(o), float(a)) for o, a in zip(opacity_pred, candidate)]

    baseline_result = evaluate(reference, baseline, opacity_ref, opacity_pred)
    candidate_result = evaluate(reference, candidate, opacity_ref, opacity_pred)
    delta = {}
    for key, value in candidate_result["area"].items():
        if key == "n":
            continue
        delta[key] = value - baseline_result["area"][key]
    delta["mse_relative"] = delta["mse_mm4"] / baseline_result["area"]["mse_mm4"]
    delta["rmse_relative"] = delta["rmse_mm2"] / baseline_result["area"]["rmse_mm2"]
    delta["mae_relative"] = delta["mae_mm2"] / baseline_result["area"]["mae_mm2"]

    bands = []
    bins = [-np.inf, 16, 20, 30, 40, np.inf]
    labels = ["A<=16", "16<A<=20", "20<A<=30", "30<A<=40", "A>40"]
    frame["reference_area_band"] = pd.cut(frame["area_mm2"], bins=bins, labels=labels)
    for band, group in frame.groupby("reference_area_band", observed=True):
        y = group["area_mm2"].to_numpy(float)
        bands.append({
            "band": str(band), "n": int(len(group)),
            "baseline": regression_metrics(y, group["baseline_area_mm2"].to_numpy(float)),
            "candidate": regression_metrics(y, group["candidate_area_mm2"].to_numpy(float)),
        })

    dims = []
    frame["dimensions"] = frame["original_width"].astype(str) + "x" + frame["original_height"].astype(str)
    for dim, group in frame.groupby("dimensions"):
        if len(group) < 5:
            continue
        y = group["area_mm2"].to_numpy(float)
        dims.append({
            "dimensions": str(dim), "n": int(len(group)),
            "baseline": regression_metrics(y, group["baseline_area_mm2"].to_numpy(float)),
            "candidate": regression_metrics(y, group["candidate_area_mm2"].to_numpy(float)),
        })

    summary = {
        "schema_version": "ccs.area-external-optimization.v4",
        "status": "complete",
        "external_candidate_evaluation_count": 1,
        "external_labels_used_for_fitting_or_selection": False,
        "cohort": {"records": len(frame), "patient_groups": int(frame["patient_group_id"].nunique())},
        "frozen_plan": plan,
        "baseline": baseline_result,
        "candidate": candidate_result,
        "delta_candidate_minus_baseline": {"area": delta},
        "by_reference_area": bands,
        "by_image_dimensions": dims,
        "paired_bootstrap": paired_bootstrap(frame),
    }
    (OUT / "external_optimization_v4_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    export_columns = [
        "sample_id", "patient_group_id", "source_grade", "pred_opacity", "area_mm2", "wtw_mm",
        "baseline_area_mm2", "candidate_area_mm2", "baseline_error_mm2", "candidate_error_mm2",
        "true_ccs", "baseline_ccs", "candidate_ccs",
    ]
    frame.to_csv(OUT / "external_optimization_v4_predictions.csv", index=False, columns=export_columns)
    print(json.dumps({
        "baseline": baseline_result["area"],
        "v4_candidate": candidate_result["area"],
        "delta": delta,
        "paired_bootstrap": summary["paired_bootstrap"]["intervals"],
        "area_le20": candidate_result["area_le20"],
        "area_le16": candidate_result["area_le16"],
        "ccs_positive": candidate_result["ccs_positive"],
        "final_ccs_acc": candidate_result["final_ccs"]["exact_accuracy"],
        "final_ccs_bal_acc": candidate_result["final_ccs"]["balanced_accuracy"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
