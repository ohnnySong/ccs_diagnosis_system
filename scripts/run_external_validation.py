#!/usr/bin/env python3
"""Inference-only external validation for the two locked CCS v4 checkpoints.

No optimizer, loss-based model selection, threshold search, or training is used.
Direct patient identifiers are not written to output artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import sklearn
import torch
import torchvision
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from ccs_model.architecture_v4 import CcsMultiTaskV4
from ccs_model.evaluate_area_grading_v4 import area_class
from ccs_model.metrics_v4 import area_metrics, binary_metrics, multiclass_metrics
from ccs_model.train_013_v4 import GRADE_MAPPING
from ccs_model.train_v4 import CcsDataset

LABEL_RE = re.compile(
    r"^(?P<wtw>\d+(?:\.\d+)?)_(?P<body>.+?)_(?P<grade>[0-3])_(?P<area>\d+(?:\.\d+)?)\.(?P<ext>jpe?g|png)$",
    re.IGNORECASE,
)
NA_RE = re.compile(
    r"^(?P<wtw>\d+(?:\.\d+)?)_(?P<body>.+?)_NA\.(?P<ext>jpe?g|png)$",
    re.IGNORECASE,
)
THREE_NAMES = ("grade_0", "grade_1", "grade_2_or_3")
AREA_NAMES = ("light", "moderate", "severe")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError(f"Cannot infer CSV columns for empty output: {path}")
    columns = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def raw_patient_group(stem: str) -> tuple[str, str]:
    """Use the stable ID when present; anonymous date-only files use a date proxy.

    The raw group string is held in memory only and is never exported.
    """
    parts = stem.split("_")
    if len(parts) >= 4 and re.fullmatch(r"20\d{6}", parts[1]) and re.fullmatch(r"\d{6}", parts[2]):
        return f"anonymous-date:{parts[1]}", "acquisition_date_proxy"
    if len(parts) >= 5 and re.fullmatch(r"20\d{6}", parts[2]):
        return f"patient-id:{parts[1].casefold()}", "stable_patient_or_encounter_id"
    if len(parts) >= 5 and re.fullmatch(r"20\d{6}", parts[3]):
        return f"medical-record-id:{parts[2].casefold()}", "stable_medical_record_id"
    short_id = re.sub(r"-\d+$", "", parts[1]).casefold()
    return f"short-id:{short_id}", "short_filename_identifier"


def parse_inventory(data_root: Path) -> tuple[list[dict], list[dict], list[dict], dict[str, str]]:
    files = sorted(path for path in data_root.rglob("*") if path.is_file())
    included: list[dict] = []
    excluded: list[dict] = []
    sample10: list[dict] = []
    raw_groups: dict[str, str] = {}
    for index, path in enumerate(files, 1):
        sample_id = f"EXT{index:04d}"
        labelled = LABEL_RE.fullmatch(path.name)
        na = NA_RE.fullmatch(path.name)
        match = labelled or na
        wtw_text = match.group("wtw") if match else "NA"
        suffix = path.suffix.lower()
        if labelled:
            deidentified = (
                f"{wtw_text}_{sample_id}_{labelled.group('grade')}_"
                f"{labelled.group('area')}{suffix}"
            )
        elif na:
            deidentified = f"{wtw_text}_{sample_id}_NA{suffix}"
        else:
            deidentified = f"{sample_id}_UNPARSED{suffix}"
        integrity_error = ""
        width = height = None
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
        except Exception as exc:  # report every damaged image without exposing its raw name
            message = str(exc).replace(str(path), sample_id).replace(path.name, sample_id)
            integrity_error = f"{type(exc).__name__}: {message}"
        base = {
            "sample_id": sample_id,
            "deidentified_filename": deidentified,
            "path": path,
            "original_width": width,
            "original_height": height,
            "integrity_error": integrity_error,
        }
        if len(sample10) < 10:
            sample10.append({
                "sample_id": sample_id,
                "deidentified_filename": deidentified,
                "wtw_mm": float(match.group("wtw")) if match else "",
                "source_grade": int(labelled.group("grade")) if labelled else "",
                "area_mm2": float(labelled.group("area")) if labelled else "",
                "parse_status": "labelled" if labelled else "NA" if na else "failed",
                "regex_matched": "labelled" if labelled else "NA" if na else "none",
            })
        if not match:
            excluded.append({**base, "exclusion_reason": "filename_parse_failure", "detail": "No full match to either anchored regex"})
            continue
        if na:
            reason = "NA_label"
            detail = "Terminal NA; excluded from all metrics"
            if integrity_error:
                reason += "+image_integrity_failure"
                detail += f"; {integrity_error}"
            excluded.append({**base, "exclusion_reason": reason, "detail": detail})
            continue
        if integrity_error:
            excluded.append({**base, "exclusion_reason": "image_integrity_failure", "detail": integrity_error})
            continue
        grade = int(labelled.group("grade"))
        wtw = float(labelled.group("wtw"))
        area = float(labelled.group("area"))
        if not math.isfinite(wtw) or wtw <= 0 or not math.isfinite(area) or area < 0:
            excluded.append({**base, "exclusion_reason": "invalid_numeric_label", "detail": f"WTW={wtw}; area={area}"})
            continue
        raw_group, group_basis = raw_patient_group(path.stem)
        raw_groups[sample_id] = raw_group
        included.append({
            **base,
            "wtw_mm": wtw,
            "source_grade": grade,
            "three_class": min(grade, 2),
            "binary": int(grade >= 2),
            "area_mm2": area,
            "area_grade": area_class(area),
            "group_basis": group_basis,
        })
    # Anonymous sequential group IDs are assigned deterministically but raw IDs are not saved.
    group_ids = {raw: f"G{index:03d}" for index, raw in enumerate(sorted(set(raw_groups.values())), 1)}
    for row in included:
        row["patient_group_id"] = group_ids[raw_groups[row["sample_id"]]]
    return included, excluded, sample10, group_ids


def infer(model: CcsMultiTaskV4, dataset: CcsDataset, device: torch.device, task: str) -> list[dict]:
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    results: list[dict] = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, 1):
            image = batch["image"].to(device, non_blocking=True)
            wtw = batch["wtw_mm"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(image, wtw, compute_geometry=False)
            if task == "joint":
                probabilities = output.severity_probabilities.float().cpu().numpy()
                collapsed = output.collapsed_probability.float().cpu().numpy()
                areas = output.opening_area_mm2.float().cpu().numpy()
                for probability, positive, area in zip(probabilities, collapsed, areas, strict=True):
                    results.append({
                        "joint_p_grade_0": float(probability[0]),
                        "joint_p_grade_1": float(probability[1]),
                        "joint_p_grade_2_or_3": float(probability[2]),
                        "joint_collapsed_probability": float(positive),
                        "pred_area_mm2": float(area),
                    })
            elif task == "binary":
                probabilities = output.binary_probability.float().cpu().numpy()
                results.extend({"binary_positive_probability": float(value)} for value in probabilities)
            else:
                raise ValueError(task)
            print(f"{task}: batch {batch_index}/{len(loader)}", flush=True)
    return results


def bootstrap_binary(reference: np.ndarray, prediction: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    tn = int(((reference == 0) & (prediction == 0)).sum())
    fp = int(((reference == 0) & (prediction == 1)).sum())
    fn = int(((reference == 1) & (prediction == 0)).sum())
    tp = int(((reference == 1) & (prediction == 1)).sum())
    result = {
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "accuracy": (tp + tn) / len(reference),
    }
    if len(np.unique(reference)) == 2:
        result["auroc"] = float(roc_auc_score(reference, probability))
        result["auprc"] = float(average_precision_score(reference, probability))
    return result


def grouped_bootstrap(rows: list[dict], repetitions: int, seed: int) -> dict:
    groups = sorted({row["patient_group_id"] for row in rows})
    members = {group: np.array([i for i, row in enumerate(rows) if row["patient_group_id"] == group]) for group in groups}
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {}
    for _ in range(repetitions):
        sampled_groups = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([members[group] for group in sampled_groups])
        selected = [rows[int(i)] for i in indices]
        y3 = np.array([row["three_class"] for row in selected])
        p3 = np.array([row["pred_three_class"] for row in selected])
        yb = np.array([row["binary"] for row in selected])
        pb = np.array([row["pred_binary"] for row in selected])
        sb = np.array([row["binary_positive_probability"] for row in selected])
        ya = np.array([row["area_mm2"] for row in selected])
        pa = np.array([row["pred_area_mm2"] for row in selected])
        yg = np.array([row["area_grade"] for row in selected])
        pg = np.array([row["pred_area_grade"] for row in selected])
        three = multiclass_metrics(y3.tolist(), p3.tolist(), THREE_NAMES)
        binary = bootstrap_binary(yb, pb, sb)
        area = area_metrics(ya.tolist(), pa.tolist())
        grading = multiclass_metrics(yg.tolist(), pg.tolist(), AREA_NAMES)
        current = {
            "three_class.accuracy": three["exact_accuracy"],
            "three_class.balanced_accuracy": three["balanced_accuracy"],
            "three_class.macro_f1": three["macro_f1"],
            "binary.sensitivity": binary["sensitivity"],
            "binary.specificity": binary["specificity"],
            "binary.accuracy": binary["accuracy"],
            "binary.auroc": binary.get("auroc"),
            "binary.auprc": binary.get("auprc"),
            "area.mae_mm2": area["mae_mm2"],
            "area.rmse_mm2": area["rmse_mm2"],
            "area.signed_bias_mm2": area["signed_bias_mm2"],
            "area.bland_altman_lower_mm2": area["bland_altman_lower_mm2"],
            "area.bland_altman_upper_mm2": area["bland_altman_upper_mm2"],
            "area.within_1_mm2": area["within_1_mm2"],
            "area.within_2_mm2": area["within_2_mm2"],
            "area_grading.accuracy": grading["exact_accuracy"],
            "area_grading.balanced_accuracy": grading["balanced_accuracy"],
            "area_grading.macro_f1": grading["macro_f1"],
        }
        for name, value in current.items():
            if value is not None and math.isfinite(float(value)):
                values.setdefault(name, []).append(float(value))
    intervals = {
        name: {
            "lower": float(np.percentile(series, 2.5)),
            "upper": float(np.percentile(series, 97.5)),
            "valid_replicates": len(series),
        }
        for name, series in values.items()
    }
    return {
        "method": "nonparametric patient-cluster bootstrap with replacement; all images/eyes from a sampled group stay together",
        "repetitions_requested": repetitions,
        "seed": seed,
        "patient_group_count": len(groups),
        "interval_type": "two-sided 95% percentile interval",
        "intervals": intervals,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--joint-checkpoint", type=Path, required=True)
    parser.add_argument("--binary-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1000:
        raise ValueError("At least 1000 bootstrap repetitions are required")
    started = datetime.now(timezone.utc).astimezone()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, excluded, sample10, _ = parse_inventory(args.data_root)
    if not rows:
        raise RuntimeError("No labelled, readable images available for inference")
    print(f"Parsed inventory: included={len(rows)}, excluded={len(excluded)}", flush=True)
    write_csv(args.output / "sample_10_parse_validation.csv", sample10)
    write_csv(
        args.output / "excluded_samples.csv",
        excluded,
        ["sample_id", "deidentified_filename", "exclusion_reason", "detail", "original_width", "original_height"],
    )

    # Exercise the exact project inference preprocessing; no training transforms are enabled.
    dataset_rows = [{
        "local_image_path": str(row["path"].relative_to(args.data_root)),
        "ccs_grade": row["source_grade"],
        "opening_area_mm2": row["area_mm2"],
        "wtw_mm": row["wtw_mm"],
    } for row in rows]
    dataset = CcsDataset(dataset_rows, args.data_root, size=320, train=False, grade_mapping=GRADE_MAPPING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This remote evaluation requires CUDA")

    joint_checkpoint = torch.load(args.joint_checkpoint, map_location="cpu", weights_only=False)
    if joint_checkpoint.get("architecture") != "ccs.grade-0-1-23-area.v4":
        raise ValueError("Unexpected joint checkpoint architecture")
    joint = CcsMultiTaskV4(pretrained=False)
    joint.load_state_dict(joint_checkpoint["state_dict"], strict=True)
    joint.requires_grad_(False).to(device).eval()
    joint_results = infer(joint, dataset, device, "joint")
    del joint
    torch.cuda.empty_cache()

    binary_checkpoint = torch.load(args.binary_checkpoint, map_location="cpu", weights_only=False)
    if binary_checkpoint.get("architecture") != "ccs.binary-area.v4":
        raise ValueError("Unexpected binary checkpoint architecture")
    binary = CcsMultiTaskV4(pretrained=False)
    binary.load_state_dict(binary_checkpoint["state_dict"], strict=True)
    binary.requires_grad_(False).to(device).eval()
    binary_results = infer(binary, dataset, device, "binary")
    del binary
    torch.cuda.empty_cache()

    prediction_rows: list[dict] = []
    for row, joint_result, binary_result in zip(rows, joint_results, binary_results, strict=True):
        row.update(joint_result)
        row.update(binary_result)
        row["pred_three_class"] = int(np.argmax([row["joint_p_grade_0"], row["joint_p_grade_1"], row["joint_p_grade_2_or_3"]]))
        row["pred_binary"] = int(row["binary_positive_probability"] >= 0.5)
        row["joint_collapsed_pred"] = int(row["joint_collapsed_probability"] >= 0.5)
        row["area_error_mm2"] = row["pred_area_mm2"] - row["area_mm2"]
        row["abs_area_error_mm2"] = abs(row["area_error_mm2"])
        row["pred_area_grade"] = area_class(row["pred_area_mm2"])
        prediction_rows.append({
            key: value for key, value in row.items()
            if key not in {"path", "integrity_error"}
        })
    write_csv(args.output / "predictions.csv", prediction_rows)

    y3 = [row["three_class"] for row in rows]
    p3 = [row["pred_three_class"] for row in rows]
    yb = [row["binary"] for row in rows]
    pb = [row["pred_binary"] for row in rows]
    sb = [row["binary_positive_probability"] for row in rows]
    joint_sb = [row["joint_collapsed_probability"] for row in rows]
    joint_pb = [row["joint_collapsed_pred"] for row in rows]
    ya = [row["area_mm2"] for row in rows]
    pa = [row["pred_area_mm2"] for row in rows]
    yg = [row["area_grade"] for row in rows]
    pg = [row["pred_area_grade"] for row in rows]
    three = multiclass_metrics(y3, p3, THREE_NAMES)
    binary_result = binary_metrics(yb, pb, sb)
    joint_collapsed = binary_metrics(yb, joint_pb, joint_sb)
    area = area_metrics(ya, pa)
    grading = multiclass_metrics(yg, pg, AREA_NAMES)
    # AUROC is tie-invariant here. Use sklearn's threshold-grouped average precision
    # consistently for the primary AUPRC, PR curve, and bootstrap. Preserve the
    # project's legacy positive-first tie ordering only as an audit field.
    assert math.isclose(binary_result["auroc"], roc_auc_score(yb, sb), abs_tol=1e-12)
    for result, reference, probability in (
        (binary_result, yb, sb),
        (joint_collapsed, yb, joint_sb),
    ):
        result["auprc_project_custom_tie_order"] = result["auprc"]
        result["auprc"] = float(average_precision_score(reference, probability))

    fpr, tpr, roc_thresholds = roc_curve(yb, sb)
    precision, recall, pr_thresholds = precision_recall_curve(yb, sb)
    roc_rows = [
        {"point": i, "fpr": float(f), "tpr": float(t), "threshold": float(threshold)}
        for i, (f, t, threshold) in enumerate(zip(fpr, tpr, roc_thresholds, strict=True))
    ]
    pr_rows = []
    for i, (p, r) in enumerate(zip(precision, recall, strict=True)):
        pr_rows.append({
            "point": i,
            "recall": float(r),
            "precision": float(p),
            "threshold": float(pr_thresholds[i]) if i < len(pr_thresholds) else "",
        })
    write_csv(args.output / "roc_curve.csv", roc_rows)
    write_csv(args.output / "pr_curve.csv", pr_rows)

    top10 = sorted(prediction_rows, key=lambda row: (-row["abs_area_error_mm2"], row["sample_id"]))[:10]
    write_csv(args.output / "top10_area_errors.csv", top10)
    distributions = {
        "source_grade": dict(sorted(Counter(str(row["source_grade"]) for row in rows).items())),
        "three_class": {name: y3.count(i) for i, name in enumerate(THREE_NAMES)},
        "binary": {"light": yb.count(0), "moderate_or_severe": yb.count(1)},
        "area_reference_grade": {name: yg.count(i) for i, name in enumerate(AREA_NAMES)},
        "area_predicted_grade": {name: pg.count(i) for i, name in enumerate(AREA_NAMES)},
        "exclusions": dict(sorted(Counter(row["exclusion_reason"] for row in excluded).items())),
        "group_basis": dict(sorted(Counter(row["group_basis"] for row in rows).items())),
    }
    environment = {
        "timestamp_local": started.isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "sklearn": sklearn.__version__,
        "precision": "CUDA float16 autocast; outputs converted to float32 before metrics",
    }
    summary = {
        "schema_version": "ccs.external-validation.v1",
        "status": "complete",
        "evidence_type": "newly_run",
        "scope": "external_validation_inference_only",
        "training_or_finetuning_performed": False,
        "external_threshold_or_checkpoint_selection_performed": False,
        "environment": environment,
        "input": {
            "data_root": str(args.data_root),
            "image_file_count": len(rows) + len(excluded),
            "evaluated_image_count": len(rows),
            "excluded_image_count": len(excluded),
            "patient_group_count": len({row["patient_group_id"] for row in rows}),
            "distributions": distributions,
            "parsing": {
                "labelled_regex": LABEL_RE.pattern,
                "NA_regex": NA_RE.pattern,
                "flags": "re.IGNORECASE; fullmatch",
                "sample_10_verified": len(sample10) == 10 and all(row["parse_status"] != "failed" for row in sample10),
            },
            "preprocessing": {
                "implementation": "ccs_model.train_v4.CcsDataset(train=False)",
                "size": [320, 320],
                "resize": "EXIF transpose; RGB; PIL thumbnail LANCZOS preserving aspect ratio; centered black canvas",
                "center_crop_or_stretch": False,
                "top_left_mask": "tensor[:, :round(320*0.06), :round(320*0.35)] = 0",
                "normalization": "ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]",
                "wtw": "per-image filename WTW passed to model",
                "compute_geometry": False,
            },
        },
        "checkpoints": {
            "joint": {
                "path": str(args.joint_checkpoint),
                "sha256": sha256(args.joint_checkpoint),
                "epoch": joint_checkpoint["epoch"],
                "architecture": joint_checkpoint["architecture"],
                "internal_validation": joint_checkpoint["validation"],
            },
            "binary": {
                "path": str(args.binary_checkpoint),
                "sha256": sha256(args.binary_checkpoint),
                "epoch": binary_checkpoint["epoch"],
                "architecture": binary_checkpoint["architecture"],
                "internal_validation": binary_checkpoint["validation"],
            },
        },
        "protocol": {
            "three_class": "source 0 -> grade_0; source 1 -> grade_1; source 2/3 -> grade_2_or_3; joint severity argmax",
            "binary_primary": "dedicated binary sigmoid head directly estimates P(moderate)+P(severe); threshold fixed at 0.5; AUPRC uses sklearn threshold-grouped average precision",
            "joint_collapsed_secondary": "joint severity probabilities P(moderate)+P(severe); threshold fixed at 0.5; no model selection",
            "area": "joint opening_area_mm2 regression output",
            "area_grading": "light >16; moderate 12<area<=16; severe <=12 mm2; no threshold tuning",
            "aggregation": "image-level point estimates; patient-group bootstrap",
        },
        "results": {
            "three_class": three,
            "binary": binary_result,
            "joint_collapsed_secondary": joint_collapsed,
            "area": area,
            "area_grading": grading,
        },
        "bootstrap": grouped_bootstrap(rows, args.bootstrap, 20261130),
        "top10_area_errors": top10,
        "privacy": "Output sample filenames and group IDs are deidentified; raw patient identifiers and images are not exported",
    }
    finished = datetime.now(timezone.utc).astimezone()
    summary["environment"]["timestamp_finished_local"] = finished.isoformat()
    summary["environment"]["duration_seconds"] = (finished - started).total_seconds()
    (args.output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "included": len(rows),
        "excluded": len(excluded),
        "patient_groups": summary["input"]["patient_group_count"],
        "three_class_accuracy": three["exact_accuracy"],
        "binary_accuracy": binary_result["accuracy"],
        "binary_auroc": binary_result["auroc"],
        "area_mae": area["mae_mm2"],
        "duration_seconds": summary["environment"]["duration_seconds"],
        "output": str(args.output / "metrics.json"),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
