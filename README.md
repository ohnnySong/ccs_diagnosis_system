# CCS Diagnosis System

Research code and release artifacts for capsular contraction syndrome (CCS) image assessment.

## Document v3.0 Full-Pipeline Upgrade (2026-12-12)

Following `configs/ccs_document_v3.yaml` and `ccs_model/ccs_rules_v3.py`, all three stages were upgraded with zero-leakage end-to-end training strictly on development data (external labels were never used for training, calibration, ensembling, or thresholding):

- **NA Quality Gate v2** (`ConvNeXt-Tiny + Swin-V2-T`, Youden's J threshold `0.36` selected on dev val): Internal test (337 images) Balanced Accuracy **87.76%** (AUROC **0.9475**); External (591 images) Accuracy **67.51%**, Balanced Accuracy **73.13%** (+2.11 pp), NA Sensitivity **55.75%** (+9.71 pp), AUPRC **0.9252**.
- **Four-Class Opacity v2 Clean** (`ConvNeXt-Tiny + Swin-V2-T`, 5-fold CV + 4-view TTA + OOF logit prior adjustment): External (200 gradable images) Accuracy **68.00%** (+6.50 pp), Balanced Accuracy **67.11%** (+4.78 pp), Macro-F1 **66.91%** (+5.51 pp), QWK **0.7579**, Macro ROC-AUC **0.8754** (matching internal holdout **0.8758**).
- **Opening Area Regression v4** (`DINOv2-ViT-B/14 + ConvNeXt-Tiny + Swin-V2-T`, 5-fold CV + 6-view multi-scale TTA + nested-OOF linear de-shrinking calibration): Internal blind holdout (177 images) MSE **7.1647 mm⁴** / RMSE **2.6767 mm²** / R² **0.8693**; External (200 images, 104 patient groups) MSE **27.2686 mm⁴** (−28.85%, 95% paired CI `[−16.90, −6.22]`), RMSE/RMSD **5.2219 mm²** (−15.65%, 95% CI `[−1.31, −0.62]`), MAE **3.8174 mm²** (−13.83%), R² **0.6283**.
- **Final CCS (Opacity v2 + Area v4, 200 images)**: CCS-positive Sensitivity **100.00%** (7/7), Specificity **97.93%** (189/193), Accuracy **98.00%**, Balanced Accuracy **98.96%**; 3-class Balanced Accuracy **79.31%** (+3.33 pp). Full 591-image end-to-end accuracy improved to **66.50%** (3-class) / **67.01%** (CCS-positive).

Full internal/external summary tables and aggregate JSON metrics are in `docs/CCS_FULL_PIPELINE_INTERNAL_EXTERNAL_SUMMARY_20261212.md`, `docs/CCS_AREA_OPTIMIZATION_V4_REPORT.md`, and `results/document_v3_v4_20261212/`.

## Released model (Historical v4-external-20261130)

The `v4-external-20261130` release contains two ConvNeXt-Tiny-based checkpoints:

- `ccs_joint_v4_epoch8.pt`: grade 0 / grade 1 / grade 2-or-3 classification plus continuous opening-area regression.
- `ccs_binary_v4_epoch7.pt`: light versus moderate-or-severe classification plus auxiliary area regression.

Both checkpoints use 320 × 320 RGB input with isotropic letterboxing. Their SHA-256 hashes are provided in `checksums.txt` attached to the release.

## External validation

The fixed checkpoints were evaluated without retraining or threshold tuning on 200 labelled images from 104 patient groups. The source archive contained 592 images; 391 NA-labelled images and one unparseable filename were excluded.

| Metric | Result |
|---|---:|
| Three-class accuracy | 74.50% |
| Binary accuracy | 81.00% |
| Binary AUROC | 0.8915 |
| Opening-area MAE | 4.57 mm² |

Aggregate metrics, patient-cluster bootstrap intervals, ROC/PR curves, and the successful run log are in `results/external_validation/`.

## Repository layout

- `ccs_model/`: architecture, preprocessing, training, and evaluation code.
- `configs/`: model and evaluation contract.
- `scripts/run_external_validation.py`: fixed-checkpoint external evaluation.
- `results/training/`: training histories, run summaries, and internal validation metrics.
- `results/external_validation/`: aggregate external metrics and curves.
- `docs/`: architecture and experiment reports.
- `tests/`: architecture and metric unit tests.

## Installation

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## External evaluation

Download both checkpoints from the GitHub release, then run on a CUDA machine:

```bash
python scripts/run_external_validation.py \
  --data-root /path/to/external/images \
  --joint-checkpoint /path/to/ccs_joint_v4_epoch8.pt \
  --binary-checkpoint /path/to/ccs_binary_v4_epoch7.pt \
  --output results/new_external_validation \
  --bootstrap 2000
```

The input filename contract and de-identification behavior are documented in the evaluation script. The script requires labelled evaluation images and does not train or fine-tune the models.

## Data availability

No raw clinical images, patient-level manifests, direct identifiers, per-image predictions, or private review files are included in this repository or its release.

The released checkpoints and aggregate results support inference and methods auditing. Full reproduction of the reported training runs requires the private 1,471-image development dataset and its patient/eye-grouped split, which are not part of this release.

Later reviewed-label and feature-specialist scripts are retained for research traceability. They are experimental and are not the externally validated release model.

## Limitations

This is research software, not a clinical diagnostic device. External performance is specific to the evaluated dataset and fixed preprocessing protocol. Area predictions should not replace clinically verified measurements. The geometric segmentation and WTW endpoint heads were not used in the external evaluation (`compute_geometry=False`). The source dataset, annotation process, and model governance constraints apply to any downstream use.
