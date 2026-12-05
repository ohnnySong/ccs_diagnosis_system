# CCS v4 external-validation release

Released artifacts:

- `ccs_joint_v4_epoch8.pt`: three-class severity and opening-area joint checkpoint, selected at epoch 8.
- `ccs_binary_v4_epoch7.pt`: light versus moderate-or-severe checkpoint, selected at epoch 7.
- `checksums.txt`: SHA-256 checksums for both checkpoint files.

The checkpoints were fixed before the 2026-11-30 external evaluation. No external-image training, fine-tuning, checkpoint selection, or threshold tuning was performed.

The source repository contains training histories, internal validation results, aggregate external metrics, bootstrap intervals, and evaluation code. Raw clinical images and patient-level artifacts are not distributed.
