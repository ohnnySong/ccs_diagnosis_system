#!/usr/bin/env python3
"""One-shot external evaluation of the upgraded full CCS pipeline:
- NA Quality Gate v2 (frozen_qc_v2.json) on 591 external images
- Zero-leakage 4-class Opacity v2 (frozen_opacity_v2.json) on 200 external gradable images
- Frozen Area v4 predictions (outputs/ccs_area_optimization_v4_20261209/external_optimization_v4_predictions.csv)
- Combined Final CCS (Opacity v2 + Area v4) on 200 gradable images
- Gated Downstream (QC v2 pass ∩ gradable) + 591-image End-to-End CCS accuracy
All external labels are used STRICTLY for evaluation, NEVER for fitting/selection/thresholding.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import average_precision_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "working_files/ccs_qc_v2"))
sys.path.insert(0, str(ROOT / "working_files/ccs_opacity_v2_clean"))

from ccs_model.ccs_rules_v3 import area_stratum, final_ccs
from ccs_model.metrics_v4 import area_metrics, multiclass_metrics
from train_qc_v2 import QCNetV2, binary_qc_metrics, predict_probs as predict_qc_probs
from train_opacity_v2_clean import OpacityNetV2Clean, opacity_metrics, predict_logits as predict_op_logits

DATA_ROOT = ROOT / "tmp/external_val_20261130"
BASELINE_DIR = ROOT / "outputs/ccs_external_validation_20261130/document_v3_four_class"
QC_PLAN = ROOT / "outputs/ccs_qc_v2_20261212/frozen_qc_v2.json"
OP_PLAN = ROOT / "outputs/ccs_opacity_v2_clean_20261212/frozen_opacity_v2.json"
AREA_V4_CSV = ROOT / "outputs/ccs_area_optimization_v4_20261209/external_optimization_v4_predictions.csv"
OUT = ROOT / "outputs/ccs_full_pipeline_v4_20261212"

CCS_NAMES = ("negative", "mild_positive", "severe_positive")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_qc_inventory():
    eval_path = ROOT / "outputs/ccs_external_validation_20261130/quality_gate_reconstructed_v1/scripts/evaluate_qc_external.py"
    spec = importlib.util.spec_from_file_location("qc_ext_runner", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.inventory(DATA_ROOT)


def load_gradable_inventory():
    runner_path = BASELINE_DIR / "run_document_v3_external.py"
    spec = importlib.util.spec_from_file_location("doc_v3_runner", runner_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, _ = mod.parse_inventory(DATA_ROOT)
    return rows


def prep_qc_u8(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    ImageDraw.Draw(image).rectangle((0, 0, round(image.width * 0.35), round(image.height * 0.06)), fill=(0, 0, 0))
    side = round(min(image.size) * 0.80)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((320, 320), Image.Resampling.BICUBIC)
    return TF.pil_to_tensor(image)


def prep_letterbox_u8(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((320, 320), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (320, 320))
    canvas.paste(image, ((320 - image.width) // 2, (320 - image.height) // 2))
    return TF.pil_to_tensor(canvas)


def binary_metrics(ref: list[int], pred: list[int]) -> dict:
    m = [[0, 0], [0, 0]]
    for r, p in zip(ref, pred):
        m[r][p] += 1
    tn, fp = m[0]
    fn, tp = m[1]
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    ppv = tp / (tp + fp) if tp + fp else None
    npv = tn / (tn + fn) if tn + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    ba = 0.5 * (sens + spec) if sens is not None and spec is not None else None
    return {
        "confusion_matrix": m, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(ref), "sensitivity": sens, "specificity": spec,
        "precision_ppv": ppv, "npv": npv, "f1": f1, "balanced_accuracy": ba,
    }


def group_bootstrap(groups: np.ndarray, fn, repetitions: int = 2000, seed: int = 20261212) -> dict:
    uniq = sorted(set(groups.tolist()))
    idx_map = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(repetitions):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[str(g)] for g in drawn])
        vals = fn(idx)
        for k, v in vals.items():
            if v is not None and math.isfinite(float(v)):
                samples.setdefault(k, []).append(float(v))
    return {
        k: {"lower": float(np.percentile(v, 2.5)), "upper": float(np.percentile(v, 97.5)), "valid_replicates": len(v)}
        for k, v in samples.items()
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Full pipeline external eval device: {device}", flush=True)

    # 1. Evaluate QC v2 on 591 external images
    qc_plan = json.loads(QC_PLAN.read_text())
    qc_inv = [r for r in load_qc_inventory() if r["reference_quality"] is not None]
    assert len(qc_inv) == 591, f"Expected 591 QC rows, got {len(qc_inv)}"
    qc_u8 = [prep_qc_u8(DATA_ROOT / r["local_image_path"]) for r in qc_inv]
    qc_y = np.array([int(r["reference_quality"]) for r in qc_inv])
    qc_groups = np.array([str(r["patient_group_id"]) for r in qc_inv])

    qc_by_b = {b: [] for b, w in qc_plan["backbone_weights"].items() if w > 0}
    for mem in qc_plan["members"]:
        b = mem["backbone"]
        if b not in qc_by_b:
            continue
        p = ROOT / mem["path"]
        assert sha256(p) == mem["sha256"], f"QC SHA-256 mismatch: {p}"
        saved = torch.load(p, map_location="cpu", weights_only=False)
        m = QCNetV2(b, pretrained=False, dropout=0.40).to(device)
        m.load_state_dict(saved["state_dict"], strict=True)
        qc_by_b[b].append(predict_qc_probs(m, qc_u8, device, tta4=bool(qc_plan["use_tta4"])))
        print(f"QC predicted {p.name}", flush=True)
        del m

    qc_probs = sum(float(w) * np.mean(qc_by_b[b], axis=0) for b, w in qc_plan["backbone_weights"].items() if w > 0)
    qc_tau = float(qc_plan["threshold"])
    qc_metrics = binary_qc_metrics(qc_y, qc_probs, qc_tau)
    qc_boot = group_bootstrap(
        qc_groups,
        lambda idx: {
            k: binary_qc_metrics(qc_y[idx], qc_probs[idx], qc_tau)[k]
            for k in ("accuracy", "balanced_accuracy", "macro_f1", "NA_sensitivity_recall", "gradable_specificity", "roc_auc")
        },
    )
    print("\n=== EXTERNAL QC v2 (591) ===", json.dumps(qc_metrics, indent=2), flush=True)

    # 2. Evaluate Opacity v2 Clean on 200 external gradable images
    op_plan = json.loads(OP_PLAN.read_text())
    grad_inv = load_gradable_inventory()
    area_df = pd.read_csv(AREA_V4_CSV)
    assert [r["sample_id"] for r in grad_inv] == area_df["sample_id"].tolist(), "Sample order mismatch"
    grad_u8 = [prep_letterbox_u8(r["path"]) for r in grad_inv]
    op_y = area_df["source_grade"].to_numpy(int)
    area_y = area_df["area_mm2"].to_numpy(float)
    area_v4 = area_df["candidate_area_mm2"].to_numpy(float)
    grad_groups = area_df["patient_group_id"].astype(str).to_numpy()

    op_by_b = {b: [] for b, w in op_plan["backbone_weights"].items() if w > 0}
    for mem in op_plan["members"]:
        b = mem["backbone"]
        if b not in op_by_b:
            continue
        p = ROOT / mem["path"]
        assert sha256(p) == mem["sha256"], f"Opacity SHA-256 mismatch: {p}"
        saved = torch.load(p, map_location="cpu", weights_only=False)
        m = OpacityNetV2Clean(b, pretrained=False, dropout=0.40).to(device)
        m.load_state_dict(saved["state_dict"], strict=True)
        op_by_b[b].append(predict_op_logits(m, grad_u8, device, tta4=bool(op_plan["use_tta4"])))
        print(f"Opacity predicted {p.name}", flush=True)
        del m

    op_logits = sum(float(w) * np.mean(op_by_b[b], axis=0) for b, w in op_plan["backbone_weights"].items() if w > 0)
    if op_plan["logit_adjustment"]["enabled"]:
        priors = np.array(op_plan["train_priors"], dtype=np.float64)
        op_logits = op_logits - float(op_plan["logit_adjustment"]["tau"]) * np.log(priors)[None, :]
    op_metrics = opacity_metrics(op_y, op_logits)
    op_pred = op_logits.argmax(1)
    print("\n=== EXTERNAL OPACITY v2 (200) ===", json.dumps({k: op_metrics[k] for k in ("exact_accuracy", "balanced_accuracy", "macro_f1", "qwk", "macro_roc_auc_ovr", "confusion_matrix")}, indent=2), flush=True)

    # 3. Combined Final CCS (Opacity v2 + Area v4) on 200 gradable images
    ccs_true = np.array([final_ccs(int(o), float(a)) for o, a in zip(op_y, area_y)])
    ccs_pred = np.array([final_ccs(int(o), float(a)) for o, a in zip(op_pred, area_v4)])
    final_ccs_m = multiclass_metrics(ccs_true.tolist(), ccs_pred.tolist(), CCS_NAMES)
    ccs_pos_m = binary_metrics((ccs_true > 0).astype(int).tolist(), (ccs_pred > 0).astype(int).tolist())
    print("\n=== EXTERNAL FINAL CCS (Opacity v2 + Area v4, 200) ===", json.dumps({"final_ccs": final_ccs_m, "ccs_positive": ccs_pos_m}, indent=2), flush=True)

    # 4. Gated Downstream + 591-image End-to-End CCS (QC v2 + Opacity v2 + Area v4)
    qc_pass_map = {r["sample_id"]: int(p < qc_tau) for r, p in zip(qc_inv, qc_probs)}
    passed_mask = np.array([qc_pass_map[sid] == 1 for sid in area_df["sample_id"]])
    gated_n = int(passed_mask.sum())
    gated_op_m = opacity_metrics(op_y[passed_mask], op_logits[passed_mask])
    gated_area_m = area_metrics(area_y[passed_mask].tolist(), area_v4[passed_mask].tolist())
    gated_ccs_m = multiclass_metrics(ccs_true[passed_mask].tolist(), ccs_pred[passed_mask].tolist(), CCS_NAMES)
    gated_pos_m = binary_metrics((ccs_true[passed_mask] > 0).astype(int).tolist(), (ccs_pred[passed_mask] > 0).astype(int).tolist())

    # End-to-end 591: NA correctly rejected + gradable passed & downstream correct
    grad_ccs_ok = {sid: (int(t == p), int((t > 0) == (p > 0))) for sid, t, p in zip(area_df["sample_id"], ccs_true, ccs_pred)}
    e2e_3class_ok = []
    e2e_pos_ok = []
    for r, prob in zip(qc_inv, qc_probs):
        pred_na = int(prob >= qc_tau)
        if r["reference_quality"] == 1:
            e2e_3class_ok.append(int(pred_na == 1))
            e2e_pos_ok.append(int(pred_na == 1))
        else:
            if pred_na == 1:
                e2e_3class_ok.append(0)
                e2e_pos_ok.append(0)
            else:
                ok3, ok2 = grad_ccs_ok[r["sample_id"]]
                e2e_3class_ok.append(ok3)
                e2e_pos_ok.append(ok2)

    e2e_summary = {
        "total": len(qc_inv),
        "ccs_3class_correct": int(sum(e2e_3class_ok)),
        "ccs_3class_accuracy": float(np.mean(e2e_3class_ok)),
        "ccs_positive_correct": int(sum(e2e_pos_ok)),
        "ccs_positive_accuracy": float(np.mean(e2e_pos_ok)),
    }
    print("\n=== EXTERNAL END-TO-END (591) ===", json.dumps(e2e_summary, indent=2), flush=True)

    summary = {
        "schema_version": "ccs.full-pipeline-v4.external",
        "external_labels_used_for_fitting_or_selection": False,
        "qc_v2_external_591": qc_metrics,
        "qc_v2_bootstrap": qc_boot,
        "opacity_v2_external_200": op_metrics,
        "final_ccs_v4_external_200": final_ccs_m,
        "ccs_positive_v4_external_200": ccs_pos_m,
        "gated_downstream": {
            "passed_gradable_count": gated_n,
            "opacity": gated_op_m,
            "area_v4": gated_area_m,
            "final_ccs": gated_ccs_m,
            "ccs_positive": gated_pos_m,
        },
        "end_to_end_591": e2e_summary,
    }
    (OUT / "full_external_v4_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved full external summary to {OUT / 'full_external_v4_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
