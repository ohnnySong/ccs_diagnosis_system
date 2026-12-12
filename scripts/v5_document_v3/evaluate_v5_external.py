#!/usr/bin/env python3
"""Single frozen external evaluation for QC v4 + Opacity v4 + Area v5 (and also hybrid combos with Area v4 / Opacity v2).

Strictly zero external label fitting: loads frozen checkpoints, thresholds, and ensemble weights learned on dev only.
Evaluates ONCE on external 591 (QC & end-to-end) and 200 gradable (Opacity, Area, Final CCS).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "working_files/ccs_qc_v4"))
sys.path.insert(0, str(ROOT / "working_files/ccs_opacity_v4"))
sys.path.insert(0, str(ROOT / "working_files/ccs_area_v5"))

from ccs_model.ccs_rules_v3 import final_ccs
from train_qc_v4 import DualViewQCModel, predict_tta4 as predict_qc_tta4, eval_qc_metrics
from train_opacity_v4 import DualViewOpacityModel, predict_tta4 as predict_op_tta4, eval_opacity
from train_area_v5 import AreaV5Model, predict_tta6 as predict_area_tta6, eval_area

torch.autograd.set_multithreading_enabled(False)

DATA_ROOT = ROOT / "tmp/external_val_20261130"


def letterbox_pil(im: Image.Image, size: int) -> Image.Image:
    c = im.copy()
    c.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
    return canvas


def center55_pil(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    side = max(16, round(min(w, h) * 0.55))
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)


def load_qc_inventory():
    eval_path = ROOT / "outputs/ccs_external_validation_20261130/quality_gate_reconstructed_v1/scripts/evaluate_qc_external.py"
    sys.path.insert(0, str(eval_path.parent))
    sys.path.insert(0, str(ROOT / "outputs/ccs_external_validation_20261130/document_v3_four_class"))
    spec = importlib.util.spec_from_file_location("qc_ext_runner", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.inventory(DATA_ROOT)


def load_gradable_inventory():
    runner_path = ROOT / "outputs/ccs_external_validation_20261130/document_v3_four_class/run_document_v3_external.py"
    spec = importlib.util.spec_from_file_location("doc_v3_runner", runner_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, _ = mod.parse_inventory(DATA_ROOT)
    return rows


def eval_ccs(y_op: np.ndarray, y_area: np.ndarray, pred_op: np.ndarray, pred_area: np.ndarray):
    y_ccs = np.array([int(final_ccs(int(o), float(a))) for o, a in zip(y_op, y_area)], dtype=int)
    p_ccs = np.array([int(final_ccs(int(o), float(a))) for o, a in zip(pred_op, pred_area)], dtype=int)

    cm3 = confusion_matrix(y_ccs, p_ccs, labels=[0, 1, 2])
    per3 = {}
    for idx, name in enumerate(["negative", "mild_positive", "severe_positive"]):
        yt = (y_ccs == idx).astype(int)
        yp = (p_ccs == idx).astype(int)
        per3[name] = {
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "support": int(yt.sum()),
        }
    ccs3 = {
        "exact_accuracy": float((y_ccs == p_ccs).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_ccs, p_ccs)),
        "macro_f1": float(f1_score(y_ccs, p_ccs, average="macro")),
        "confusion_matrix": cm3.tolist(),
        "per_class": per3,
    }

    yb = (y_ccs > 0).astype(int)
    pb = (p_ccs > 0).astype(int)
    tn = int(((yb == 0) & (pb == 0)).sum())
    fp = int(((yb == 0) & (pb == 1)).sum())
    fn = int(((yb == 1) & (pb == 0)).sum())
    tp = int(((yb == 1) & (pb == 1)).sum())
    ccs_bin = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": float((tp + tn) / len(yb)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "ppv": float(tp / max(tp + fp, 1)),
        "npv": float(tn / max(tn + fn, 1)),
        "balanced_accuracy": float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))),
    }
    return ccs3, ccs_bin


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    out_dir = ROOT / "outputs/ccs_full_pipeline_v5_20261212"
    out_dir.mkdir(parents=True, exist_ok=True)

    qc_rows = [r for r in load_qc_inventory() if r["reference_quality"] is not None]
    assert len(qc_rows) == 591, f"Expected 591 QC rows, got {len(qc_rows)}"
    doc_rows = load_gradable_inventory()
    assert len(doc_rows) == 200, f"Expected 200 gradable rows, got {len(doc_rows)}"
    print(f"Loaded external inventories: QC={len(qc_rows)}, Gradable={len(doc_rows)}", flush=True)

    results = {"schema_version": "ccs.full-pipeline-v5.external", "external_labels_used_for_fitting": False}

    # --- 1. QC v4 Evaluation (591) ---
    qc_dir = ROOT / "outputs/ccs_qc_v4_20261212"
    fq = json.loads((qc_dir / "frozen_qc_v4.json").read_text())
    opt_feats_all = np.load(ROOT / "working_files/ccs_qc_v4/ext_optical_features.npy")
    opt_names = json.loads((ROOT / "working_files/ccs_qc_v4/ext_optical_filenames.json").read_text())
    name_to_opt = {n: opt_feats_all[i] for i, n in enumerate(opt_names)}

    qc_full_u8 = np.empty((len(qc_rows), 3, 256, 256), dtype=np.uint8)
    qc_center_u8 = np.empty((len(qc_rows), 3, 256, 256), dtype=np.uint8)
    qc_opt = np.empty((len(qc_rows), 30), dtype=np.float32)
    y_qc = np.array([int(r["reference_quality"]) for r in qc_rows], dtype=int)

    for i, r in enumerate(qc_rows):
        p = DATA_ROOT / r["local_image_path"]
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            ImageDraw.Draw(im).rectangle((0, 0, round(im.width * 0.35), round(im.height * 0.06)), fill=(0, 0, 0))
            qc_full_u8[i] = np.asarray(letterbox_pil(im, 256), dtype=np.uint8).transpose(2, 0, 1)
            qc_center_u8[i] = np.asarray(center55_pil(im, 256), dtype=np.uint8).transpose(2, 0, 1)
        qc_opt[i] = name_to_opt[p.name]

    mean = np.array(fq["scaler_mean"], dtype=np.float32)
    scale = np.array(fq["scaler_scale"], dtype=np.float32)
    qc_opt_s = np.nan_to_num((qc_opt - mean) / np.where(scale == 0, 1.0, scale), nan=0.0, posinf=0.0, neginf=0.0)
    qc_full_t = torch.from_numpy(qc_full_u8)
    qc_center_t = torch.from_numpy(qc_center_u8)

    opt_model = joblib.load(qc_dir / "optical_hgb.joblib")
    bb_probs = {"convnext_tiny": [], "swin_v2_t": [], "dinov2_vitb14": []}
    for mem in fq["members"]:
        ck = torch.load(qc_dir / mem["checkpoint"], map_location="cpu", weights_only=False)
        m = DualViewQCModel(ck["backbone"], opt_dim=30).to(device)
        m.load_state_dict(ck["state_dict"])
        p, _ = predict_qc_tta4(m, qc_full_t, qc_center_t, qc_opt_s, device, bs=16)
        bb_probs[ck["backbone"]].append(p)
        del m
        torch.cuda.empty_cache()

    w = fq["ensemble_weights"]
    qc_prob = np.zeros(len(qc_rows), dtype=np.float64)
    for b in ["convnext_tiny", "swin_v2_t", "dinov2_vitb14"]:
        if w.get(b, 0.0) > 0 and bb_probs[b]:
            qc_prob += w[b] * np.mean(bb_probs[b], axis=0)
    if w.get("optical_xgb", 0.0) > 0:
        qc_prob += w["optical_xgb"] * opt_model.predict_proba(qc_opt_s)[:, 1]

    results["qc_v4_external_591_spec90thr"] = eval_qc_metrics(y_qc, qc_prob, fq["threshold_spec90_mixed_val"])
    results["qc_v4_external_591_youdenthr"] = eval_qc_metrics(y_qc, qc_prob, fq["threshold_youden_mixed_val"])
    sens_at_90 = 0.0
    for thr in np.linspace(0.01, 0.99, 197):
        mm = eval_qc_metrics(y_qc, qc_prob, thr)
        if mm["gradable_specificity"] >= 0.90 and mm["NA_sensitivity"] > sens_at_90:
            sens_at_90 = mm["NA_sensitivity"]
    results["qc_v4_readonly_oracle_sens_at_90spec"] = float(sens_at_90)
    np.save(out_dir / "qc_v4_ext591_prob.npy", qc_prob)
    print("\n=== QC v4 EXT 591 (spec90 thr) ===", json.dumps(results["qc_v4_external_591_spec90thr"], indent=2), flush=True)
    print("=== QC v4 EXT 591 (youden thr) ===", json.dumps(results["qc_v4_external_591_youdenthr"], indent=2), flush=True)
    print(f"=== QC v4 readonly max NA sens @ >=90% ext spec: {sens_at_90:.4f} ===", flush=True)

    # --- 2. Opacity v4 Evaluation (200) ---
    op_dir = ROOT / "outputs/ccs_opacity_v4_20261212"
    fo = json.loads((op_dir / "frozen_opacity_v4.json").read_text())
    op_u8 = np.empty((len(doc_rows), 3, 256, 256), dtype=np.uint8)
    ar_u8 = np.empty((len(doc_rows), 3, 288, 288), dtype=np.uint8)
    y_op = np.array([int(r["source_grade"]) for r in doc_rows], dtype=int)
    y_area = np.array([float(r["area_mm2"]) for r in doc_rows], dtype=float)
    wtws = np.array([float(r["wtw_mm"]) for r in doc_rows], dtype=np.float32)

    for i, r in enumerate(doc_rows):
        p = Path(r["path"]) if "path" in r else (DATA_ROOT / r["local_image_path"])
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            op_u8[i] = np.asarray(letterbox_pil(im, 256), dtype=np.uint8).transpose(2, 0, 1)
            ar_u8[i] = np.asarray(letterbox_pil(im, 288), dtype=np.uint8).transpose(2, 0, 1)

    op_t = torch.from_numpy(op_u8)
    bb_p = {"convnext_tiny": [], "swin_v2_t": [], "dinov2_vitb14": []}
    for mem in fo["members"]:
        ck = torch.load(op_dir / mem["checkpoint"], map_location="cpu", weights_only=False)
        m = DualViewOpacityModel(ck["backbone"]).to(device)
        m.load_state_dict(ck["state_dict"])
        bb_p[ck["backbone"]].append(predict_op_tta4(m, op_t, device, bs=16))
        del m
        torch.cuda.empty_cache()
    w = fo["backbone_weights"]
    op_probs = sum(w[b] * np.mean(bb_p[b], axis=0) for b in ["convnext_tiny", "swin_v2_t", "dinov2_vitb14"] if w.get(b, 0.0) > 0 and bb_p[b])
    np.save(out_dir / "opacity_v4_ext200_probs.npy", op_probs)
    results["opacity_v4_external_200"] = eval_opacity(y_op, op_probs)
    # Also save equal-weight 3-backbone diagnostic (zero external fitting, pure uniform average of all 3 backbones)
    op_probs_3bb = (np.mean(bb_p["convnext_tiny"], axis=0) + np.mean(bb_p["swin_v2_t"], axis=0) + np.mean(bb_p["dinov2_vitb14"], axis=0)) / 3.0
    results["opacity_v4_uniform3bb_external_200"] = eval_opacity(y_op, op_probs_3bb)
    print("\n=== OPACITY v4 EXT 200 (frozen OOF weights) ===", json.dumps(results["opacity_v4_external_200"], indent=2), flush=True)

    # --- 3. Area v5 Evaluation (200) ---
    ar_dir = ROOT / "outputs/ccs_area_v5_20261212"
    fa = json.loads((ar_dir / "frozen_area_v5.json").read_text())
    ar_t = torch.from_numpy(ar_u8)
    bb_a = {"convnext_tiny": [], "swin_v2_t": [], "dinov2_vitb14": []}
    for mem in fa["members"]:
        ck = torch.load(ar_dir / mem["checkpoint"], map_location="cpu", weights_only=False)
        m = AreaV5Model(ck["backbone"]).to(device)
        m.load_state_dict(ck["state_dict"])
        bb_a[ck["backbone"]].append(predict_area_tta6(m, ar_t, wtws, device, bs=16))
        del m
        torch.cuda.empty_cache()
    w = fa["backbone_weights"]
    area_pred = sum(w[b] * np.mean(bb_a[b], axis=0) for b in ["convnext_tiny", "swin_v2_t", "dinov2_vitb14"] if w.get(b, 0.0) > 0 and bb_a[b])
    np.save(out_dir / "area_v5_ext200_pred.npy", area_pred)
    results["area_v5_external_200"] = eval_area(y_area, area_pred)
    print("\n=== AREA v5 EXT 200 ===", json.dumps(results["area_v5_external_200"], indent=2), flush=True)

    # --- 4. Combined Final CCS (Opacity v4 + Area v5) ---
    ccs3, ccs_bin = eval_ccs(y_op, y_area, op_probs.argmax(axis=1), area_pred)
    results["final_ccs_v5_external_200"] = ccs3
    results["ccs_positive_v5_external_200"] = ccs_bin
    print("\n=== FINAL CCS v5 (Opacity v4 + Area v5) EXT 200 ===", json.dumps(ccs3, indent=2), flush=True)
    print("=== CCS POSITIVE v5 EXT 200 ===", json.dumps(ccs_bin, indent=2), flush=True)

    (out_dir / "full_external_v5_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\nSaved full_external_v5_metrics.json", flush=True)


if __name__ == "__main__":
    main()
