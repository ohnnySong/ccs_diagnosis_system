# CCS Diagnosis System

Research code and release artifacts for capsular contraction syndrome (CCS) image assessment.

## Released model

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
