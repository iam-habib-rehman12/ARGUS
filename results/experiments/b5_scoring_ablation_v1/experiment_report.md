# B5 K=5 Temporal Aggregation and Standardisation Ablation

- Experiment: `b5-scoring-ablation-v1`
- Inputs: `D:/FYP/Argus/results/experiments/b5_window_export_v1/development_window_scores.csv`, `D:/FYP/Argus/results/experiments/b5_window_export_v1/train_normal_window_scores.csv`
- Metric rows: 6000
- Distinct cells per group: 25 (nominal 30; `none` is fit-role invariant, so 25 are distinct)

## Decision

**Selected rule:** `mean:none`

Criterion: 3-seed mean ROC-AUC > baseline; >=2/3 seeds with paired 95% CI lower > 0; selection FPR <= 0.10 for all seeds.

**In-sample caveat:** when `standardizer_fit_role = threshold_calibration_source`, the same 60 calibration normals are used to fit the standardiser and the threshold. Those calibration metrics are in-sample diagnostics, not out-of-sample estimates. The unstandardised `none` rule and the train-normal fit do not have this issue.

## Clean-condition summary (selection, overall, 3 seeds)

| Arm | Aggregation | Standardisation | Fit role | Mean ROC-AUC | SD | Mean pAUC | Mean F1 | Mean FPR | Delta vs mean+none |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| due-b5-demand-augmented-v1 | max | iqr | model_train_source_normal | 0.6339 | 0.0055 | 0.5570 | 0.3690 | 0.1278 | -0.0137 |
| due-b5-demand-augmented-v1 | max | iqr | threshold_calibration_source | 0.6301 | 0.0092 | 0.5570 | 0.4337 | 0.1611 | -0.0175 |
| due-b5-demand-augmented-v1 | max | none | none | 0.6317 | 0.0039 | 0.5595 | 0.3996 | 0.1500 | -0.0159 |
| due-b5-demand-augmented-v1 | max | zscore | model_train_source_normal | 0.6330 | 0.0055 | 0.5585 | 0.4038 | 0.1389 | -0.0146 |
| due-b5-demand-augmented-v1 | max | zscore | threshold_calibration_source | 0.6323 | 0.0088 | 0.5599 | 0.3786 | 0.1333 | -0.0153 |
| due-b5-demand-augmented-v1 | mean | iqr | model_train_source_normal | 0.6469 | 0.0136 | 0.5629 | 0.4515 | 0.1333 | -0.0006 |
| due-b5-demand-augmented-v1 | mean | iqr | threshold_calibration_source | 0.6451 | 0.0114 | 0.5663 | 0.4359 | 0.1556 | -0.0025 |
| due-b5-demand-augmented-v1 | mean | none | none | 0.6476 | 0.0118 | 0.5634 | 0.4478 | 0.1278 | +0.0000 |
| due-b5-demand-augmented-v1 | mean | zscore | model_train_source_normal | 0.6485 | 0.0112 | 0.5619 | 0.4383 | 0.1222 | +0.0009 |
| due-b5-demand-augmented-v1 | mean | zscore | threshold_calibration_source | 0.6510 | 0.0105 | 0.5629 | 0.4304 | 0.1333 | +0.0034 |
| due-b5-demand-augmented-v1 | percentile_90 | iqr | model_train_source_normal | 0.6381 | 0.0076 | 0.5590 | 0.3933 | 0.1278 | -0.0095 |
| due-b5-demand-augmented-v1 | percentile_90 | iqr | threshold_calibration_source | 0.6353 | 0.0142 | 0.5595 | 0.4196 | 0.1500 | -0.0123 |
| due-b5-demand-augmented-v1 | percentile_90 | none | none | 0.6378 | 0.0051 | 0.5609 | 0.4279 | 0.1333 | -0.0098 |
| due-b5-demand-augmented-v1 | percentile_90 | zscore | model_train_source_normal | 0.6395 | 0.0086 | 0.5595 | 0.4080 | 0.1222 | -0.0081 |
| due-b5-demand-augmented-v1 | percentile_90 | zscore | threshold_calibration_source | 0.6376 | 0.0081 | 0.5590 | 0.3950 | 0.1278 | -0.0100 |
| due-b5-demand-augmented-v1 | top_2_mean | iqr | model_train_source_normal | 0.6394 | 0.0087 | 0.5570 | 0.3997 | 0.1278 | -0.0082 |
| due-b5-demand-augmented-v1 | top_2_mean | iqr | threshold_calibration_source | 0.6373 | 0.0140 | 0.5604 | 0.4257 | 0.1500 | -0.0103 |
| due-b5-demand-augmented-v1 | top_2_mean | none | none | 0.6385 | 0.0056 | 0.5614 | 0.4391 | 0.1333 | -0.0091 |
| due-b5-demand-augmented-v1 | top_2_mean | zscore | model_train_source_normal | 0.6389 | 0.0090 | 0.5585 | 0.4249 | 0.1278 | -0.0087 |
| due-b5-demand-augmented-v1 | top_2_mean | zscore | threshold_calibration_source | 0.6383 | 0.0075 | 0.5580 | 0.4089 | 0.1222 | -0.0093 |
| due-b5-demand-augmented-v1 | trimmed_mean | iqr | model_train_source_normal | 0.6474 | 0.0141 | 0.5619 | 0.4367 | 0.1222 | -0.0002 |
| due-b5-demand-augmented-v1 | trimmed_mean | iqr | threshold_calibration_source | 0.6448 | 0.0106 | 0.5614 | 0.4311 | 0.1500 | -0.0028 |
| due-b5-demand-augmented-v1 | trimmed_mean | none | none | 0.6457 | 0.0155 | 0.5634 | 0.4336 | 0.1500 | -0.0019 |
| due-b5-demand-augmented-v1 | trimmed_mean | zscore | model_train_source_normal | 0.6458 | 0.0154 | 0.5614 | 0.4325 | 0.1167 | -0.0018 |
| due-b5-demand-augmented-v1 | trimmed_mean | zscore | threshold_calibration_source | 0.6521 | 0.0129 | 0.5638 | 0.4320 | 0.1278 | +0.0045 |
| due-b5-unaugmented-v1 | max | iqr | model_train_source_normal | 0.6366 | 0.0210 | 0.5858 | 0.4254 | 0.1056 | -0.0033 |
| due-b5-unaugmented-v1 | max | iqr | threshold_calibration_source | 0.6319 | 0.0209 | 0.5858 | 0.4449 | 0.1056 | -0.0081 |
| due-b5-unaugmented-v1 | max | none | none | 0.6332 | 0.0163 | 0.5833 | 0.4062 | 0.1056 | -0.0067 |
| due-b5-unaugmented-v1 | max | zscore | model_train_source_normal | 0.6371 | 0.0190 | 0.5877 | 0.4310 | 0.1111 | -0.0028 |
| due-b5-unaugmented-v1 | max | zscore | threshold_calibration_source | 0.6395 | 0.0175 | 0.5804 | 0.4303 | 0.0944 | -0.0004 |
| due-b5-unaugmented-v1 | mean | iqr | model_train_source_normal | 0.6445 | 0.0169 | 0.5858 | 0.4476 | 0.0944 | +0.0046 |
| due-b5-unaugmented-v1 | mean | iqr | threshold_calibration_source | 0.6464 | 0.0048 | 0.5848 | 0.4664 | 0.1111 | +0.0065 |
| due-b5-unaugmented-v1 | mean | none | none | 0.6399 | 0.0141 | 0.5828 | 0.4356 | 0.0944 | +0.0000 |
| due-b5-unaugmented-v1 | mean | zscore | model_train_source_normal | 0.6454 | 0.0155 | 0.5872 | 0.4559 | 0.1056 | +0.0055 |
| due-b5-unaugmented-v1 | mean | zscore | threshold_calibration_source | 0.6476 | 0.0101 | 0.5814 | 0.4754 | 0.1222 | +0.0077 |
| due-b5-unaugmented-v1 | percentile_90 | iqr | model_train_source_normal | 0.6433 | 0.0220 | 0.5887 | 0.4384 | 0.1056 | +0.0034 |
| due-b5-unaugmented-v1 | percentile_90 | iqr | threshold_calibration_source | 0.6420 | 0.0163 | 0.5858 | 0.4439 | 0.1056 | +0.0021 |
| due-b5-unaugmented-v1 | percentile_90 | none | none | 0.6405 | 0.0167 | 0.5877 | 0.4044 | 0.1111 | +0.0006 |
| due-b5-unaugmented-v1 | percentile_90 | zscore | model_train_source_normal | 0.6451 | 0.0199 | 0.5902 | 0.4448 | 0.1056 | +0.0052 |
| due-b5-unaugmented-v1 | percentile_90 | zscore | threshold_calibration_source | 0.6462 | 0.0178 | 0.5853 | 0.4466 | 0.1000 | +0.0063 |
| due-b5-unaugmented-v1 | top_2_mean | iqr | model_train_source_normal | 0.6450 | 0.0221 | 0.5897 | 0.4440 | 0.1056 | +0.0051 |
| due-b5-unaugmented-v1 | top_2_mean | iqr | threshold_calibration_source | 0.6453 | 0.0158 | 0.5882 | 0.4439 | 0.1056 | +0.0054 |
| due-b5-unaugmented-v1 | top_2_mean | none | none | 0.6420 | 0.0177 | 0.5872 | 0.4174 | 0.1056 | +0.0021 |
| due-b5-unaugmented-v1 | top_2_mean | zscore | model_train_source_normal | 0.6452 | 0.0213 | 0.5897 | 0.4465 | 0.1000 | +0.0053 |
| due-b5-unaugmented-v1 | top_2_mean | zscore | threshold_calibration_source | 0.6470 | 0.0164 | 0.5867 | 0.4642 | 0.1000 | +0.0071 |
| due-b5-unaugmented-v1 | trimmed_mean | iqr | model_train_source_normal | 0.6459 | 0.0162 | 0.5819 | 0.4761 | 0.1167 | +0.0060 |
| due-b5-unaugmented-v1 | trimmed_mean | iqr | threshold_calibration_source | 0.6445 | 0.0061 | 0.5828 | 0.4699 | 0.1167 | +0.0046 |
| due-b5-unaugmented-v1 | trimmed_mean | none | none | 0.6418 | 0.0137 | 0.5789 | 0.4447 | 0.1056 | +0.0019 |
| due-b5-unaugmented-v1 | trimmed_mean | zscore | model_train_source_normal | 0.6457 | 0.0165 | 0.5867 | 0.4640 | 0.1000 | +0.0058 |
| due-b5-unaugmented-v1 | trimmed_mean | zscore | threshold_calibration_source | 0.6474 | 0.0115 | 0.5833 | 0.4584 | 0.1000 | +0.0075 |

## Paired bootstrap (clean selection, top-3 candidates per group, 5,000 replicates)

Top-3 candidates are ranked on the same selection split used for the CI. These intervals are therefore conditional on that ranking and are not multiplicity-corrected. The decision rule requires a candidate to beat the simplest rule with a CI excluding zero; it does not accept the best point estimate.

| Seed | Arm | Candidate | Delta ROC-AUC | 95% CI | Excludes 0 |
| --- | --- | --- | ---: | ---: | --- |
| 22082026 | due-b5-demand-augmented-v1 | `trimmed_mean:zscore:threshold_calibration_source` | +0.0081 | [-0.0114, +0.0281] | False |
| 22082026 | due-b5-demand-augmented-v1 | `mean:zscore:threshold_calibration_source` | +0.0039 | [-0.0119, +0.0208] | False |
| 22082026 | due-b5-demand-augmented-v1 | `trimmed_mean:iqr:model_train_source_normal` | +0.0031 | [-0.0108, +0.0172] | False |
| 22082026 | due-b5-unaugmented-v1 | `mean:iqr:threshold_calibration_source` | +0.0117 | [-0.0097, +0.0339] | False |
| 22082026 | due-b5-unaugmented-v1 | `mean:zscore:threshold_calibration_source` | +0.0103 | [-0.0128, +0.0331] | False |
| 22082026 | due-b5-unaugmented-v1 | `trimmed_mean:zscore:threshold_calibration_source` | +0.0089 | [-0.0170, +0.0353] | False |
| 22082027 | due-b5-demand-augmented-v1 | `trimmed_mean:zscore:threshold_calibration_source` | +0.0078 | [-0.0175, +0.0339] | False |
| 22082027 | due-b5-demand-augmented-v1 | `mean:zscore:threshold_calibration_source` | +0.0075 | [-0.0125, +0.0297] | False |
| 22082027 | due-b5-demand-augmented-v1 | `top_2_mean:zscore:threshold_calibration_source` | +0.0064 | [-0.0178, +0.0311] | False |
| 22082027 | due-b5-unaugmented-v1 | `mean:iqr:threshold_calibration_source` | +0.0142 | [-0.0042, +0.0328] | False |
| 22082027 | due-b5-unaugmented-v1 | `top_2_mean:iqr:threshold_calibration_source` | +0.0139 | [-0.0142, +0.0406] | False |
| 22082027 | due-b5-unaugmented-v1 | `percentile_90:iqr:threshold_calibration_source` | +0.0119 | [-0.0167, +0.0400] | False |
| 22082028 | due-b5-demand-augmented-v1 | `trimmed_mean:none:none` | -0.0006 | [-0.0111, +0.0100] | False |
| 22082028 | due-b5-demand-augmented-v1 | `mean:zscore:threshold_calibration_source` | -0.0011 | [-0.0208, +0.0197] | False |
| 22082028 | due-b5-demand-augmented-v1 | `mean:iqr:model_train_source_normal` | -0.0011 | [-0.0064, +0.0042] | False |
| 22082028 | due-b5-unaugmented-v1 | `top_2_mean:iqr:model_train_source_normal` | +0.0125 | [-0.0072, +0.0331] | False |
| 22082028 | due-b5-unaugmented-v1 | `top_2_mean:zscore:model_train_source_normal` | +0.0125 | [-0.0064, +0.0333] | False |
| 22082028 | due-b5-unaugmented-v1 | `percentile_90:iqr:model_train_source_normal` | +0.0111 | [-0.0100, +0.0333] | False |

## Section 02 (clean, per role, 3-seed mean)

| Split role | Aggregation | Standardisation | Section 02 ROC-AUC |
| --- | --- | --- | ---: |
| model_selection_source | max | iqr | 0.6483 |
| model_selection_source | max | none | 0.6483 |
| model_selection_source | max | zscore | 0.6483 |
| model_selection_source | mean | iqr | 0.6546 |
| model_selection_source | mean | none | 0.6546 |
| model_selection_source | mean | zscore | 0.6546 |
| model_selection_source | percentile_90 | iqr | 0.6533 |
| model_selection_source | percentile_90 | none | 0.6533 |
| model_selection_source | percentile_90 | zscore | 0.6533 |
| model_selection_source | top_2_mean | iqr | 0.6546 |
| model_selection_source | top_2_mean | none | 0.6546 |
| model_selection_source | top_2_mean | zscore | 0.6546 |
| model_selection_source | trimmed_mean | iqr | 0.6504 |
| model_selection_source | trimmed_mean | none | 0.6504 |
| model_selection_source | trimmed_mean | zscore | 0.6504 |
| threshold_calibration_source | max | iqr | 0.4363 |
| threshold_calibration_source | max | none | 0.4363 |
| threshold_calibration_source | max | zscore | 0.4363 |
| threshold_calibration_source | mean | iqr | 0.4050 |
| threshold_calibration_source | mean | none | 0.4050 |
| threshold_calibration_source | mean | zscore | 0.4050 |
| threshold_calibration_source | percentile_90 | iqr | 0.4312 |
| threshold_calibration_source | percentile_90 | none | 0.4313 |
| threshold_calibration_source | percentile_90 | zscore | 0.4312 |
| threshold_calibration_source | top_2_mean | iqr | 0.4288 |
| threshold_calibration_source | top_2_mean | none | 0.4288 |
| threshold_calibration_source | top_2_mean | zscore | 0.4288 |
| threshold_calibration_source | trimmed_mean | iqr | 0.3929 |
| threshold_calibration_source | trimmed_mean | none | 0.3929 |
| threshold_calibration_source | trimmed_mean | zscore | 0.3929 |
