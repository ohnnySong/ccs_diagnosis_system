# CCS model architecture v4

## Objective

The CCS branch now has two explicit capabilities:

1. classify fibrosis severity as **light, moderate, or severe**;
2. measure the anterior capsular opening area in square millimetres.

Historical grades are mapped as `0/1 -> light`, `2 -> moderate`, and
`3 -> severe`. The clinical screening view **light vs moderate+severe** is not a
separate independently trained class: its positive probability is calculated as
`P(moderate) + P(severe)`. This keeps the three-class and collapsed evaluations
mathematically consistent.

## Architecture

The model uses a shared ConvNeXt-Tiny encoder and a feature-pyramid decoder.
The decoder predicts:

- a capsulorhexis-opening segmentation mask;
- two heatmaps for the horizontal WTW endpoints.

With the currently available scalar area labels, the primary area output is a
WTW-normalized regression constrained to a positive fraction of `WTW^2`.
The geometric decoder remains in the architecture for the dense-label upgrade.
Once opening masks and WTW endpoints are annotated, area can be computed as:

`area_mm2 = opening_pixels / wtw_diameter_px^2 * wtw_mm^2`

When a controlled external `wtw_diameter_px` measurement is supplied it takes
precedence over the predicted endpoints. The severity head combines the global
image feature, features pooled around the predicted opening boundary, and three
geometric features. This directs the classifier toward fibrosis at the opening
edge while keeping the physical measurement auditable.

## Evaluation contract

Three-class severity evaluation reports the confusion matrix, exact and
balanced accuracy, macro F1, and precision/recall/specificity/F1 for each of
light, moderate, and severe. The collapsed moderate+severe evaluation reports
sensitivity, specificity, accuracy, AUROC, and AUPRC.

Area evaluation reports MAE, RMSE, signed bias, Bland-Altman limits, and the
fractions within 1 and 2 mm2 of the reference measurement. Evaluation and
bootstrap splitting remain patient/eye grouped.

## Status

The architecture and metric contract are smoke-tested. Current scalar-label
training uses the classification and normalized-area heads; the geometric
decoder remains frozen until dense labels are available. The historical v3
frozen configurations and locked-test artifacts remain unchanged.

## Binary training result (2026-09-22)

The dedicated light versus moderate-or-severe head was trained on 1,097 images
and selected on a 374-image patient-group-disjoint validation partition. The
best checkpoint was obtained at epoch 7 with 87.17% accuracy, 84.31% F1,
0.9192 AUROC, and 0.9293 AUPRC. The auxiliary opening-area head achieved
3.12 mm2 MAE and 3.93 mm2 RMSE. The locked test set was not accessed.

The complete protocol, evidence inventory, confusion matrix, area agreement
metrics, and limitations are recorded in
`CCS_BINARY_TRAINING_REPORT_20260922.md`.
