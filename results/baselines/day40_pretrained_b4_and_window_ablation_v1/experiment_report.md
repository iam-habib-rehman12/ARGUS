# Day 40 Technical Report — Baseline B4 Real-Audio Evaluation (`WP-1.3`) & $K=5$ Window Aggregation / Score Standardisation Ablation (`WP-1.2`)

- **Experiment ID:** `day40-pretrained-b4-and-window-ablation-v1`
- **Git Commit Anchor:** `a473eca897e53be84dc661b137e04c949a3e9673`
- **Work Packages Executed:** `WP-1.2` (Window-Level $K=5$ Temporal Aggregation & `ADR-001` Score Standardisation Fit-Role Ablation) and `WP-1.3` (Baseline B4 Real-Audio Execution & Edge Profile Comparison)
- **Protected Holdout Access:** `normal_validation_source = False`, `reserved_target_adaptation_normal = False`, `final_source_test = False`, `final_target_test = False`

---

## 1. Executive Summary & Blocker Resolution

1. **`BLK-001` & `BLK-002` Resolved:** Full $K=5$ window-level anomaly scores (`window_0_score`..`window_4_score` + `score`) were computed and exported for both `model_train_source_normal` (`2,700` recordings = `13,500` windows per model; `10,800` total recording rows in `train_normal_window_scores.csv`) and `model_selection_source` + `threshold_calibration_source` (`240` recordings = `1,200` windows per model; `960` total recording rows in `development_window_scores.csv`).
2. **Bit-Exact Parity with Frozen Baselines:** The 5-window arithmetic mean of the exported window scores reproduces the frozen Day 16 (`B1`) `development_scores.csv` with `max_abs_diff = 0.000e+00` and the frozen Day 19 (`B3`) `development_scores.csv` with `max_abs_diff = 5.551e-17`.
3. **`BLK-005` (`WP-1.3`) Resolved:** Baseline B4 (`yamnet_mobilenet_v1` [Apache-2.0, `199,424` params] and `panns_cnn14_compact` [MIT, `367,168` params]) was executed on the hash-pinned Day 21 log-mel cache (`14,700` windows) strictly in frozen inference mode (`trainable_parameter_count = 0`) with train-normal-only `SpectralStandardizer` and section-conditional Ledoit-Wolf shrinkage Mahalanobis scoring.
4. **`ADR-001` Governance Harmonisation Verified:** Both `model_train_source_normal` ($n = 900$ normal recordings/section, Option A) and `threshold_calibration_source` ($n = 20$ normal recordings/section, Option B / PSD §14) were evaluated side-by-side across all 7 aggregation methods and 3 standardisation modes (`none`, `zscore`, `iqr`).

---

## 2. Unified Baseline Comparison (`B1`–`B5`) on Real Development Splits (`WP-1.3`)

| Split Role | Baseline | Method ID | Overall ROC-AUC | Overall pAUC@0.10 | Sec `00` AUC | Sec `01` AUC | Sec `02` AUC | FPR | Recall | F1 | Params | MCU Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `model_selection_source` | **B1** | `all_features_ledoit_wolf_mahalanobis_sq` | `0.6306` | `0.5482` | `0.5475` | `0.7150` | `0.6550` | `0.0833` | `0.1833` | `0.2895` | `27722` | `True` |
| `model_selection_source` | **B2** | `handcrafted_rbf_ocsvm_frozen_day13` | `0.5947` | `0.5819` | `0.5750` | `0.6250` | `0.5775` | `0.0333` | `0.2333` | `0.3684` | `non_parametric_sv` | `True` |
| `model_selection_source` | **B3** | `dense_feature_autoencoder_reconstruction_mse` | `0.6186` | `0.5102` | `0.5525` | `0.6650` | `0.6600` | `0.0833` | `0.1500` | `0.2432` | `25830` | `True` |
| `model_selection_source` | **B4-YAMNet** | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `0.5600` | `0.5424` | `0.4600` | `0.5525` | `0.6250` | `0.0500` | `0.1500` | `0.2500` | `199424` | `False` |
| `model_selection_source` | **B4-PANNs** | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `0.5600` | `0.5424` | `0.4600` | `0.5525` | `0.6250` | `0.0500` | `0.1500` | `0.2500` | `1238432` | `False` |
| `model_selection_source` | **B5** | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `0.6292` | `0.5863` | `0.6625` | `0.5500` | `0.6825` | `0.0667` | `0.2833` | `0.4198` | `34019` | `True` |
| `threshold_calibration_source` | **B1** | `all_features_ledoit_wolf_mahalanobis_sq` | `0.5936` | `0.5073` | `0.5125` | `0.8225` | `0.4975` | `0.1000` | `0.1167` | `0.1918` | `27722` | `True` |
| `threshold_calibration_source` | **B2** | `handcrafted_rbf_ocsvm_frozen_day13` | `0.5506` | `0.5249` | `0.5375` | `0.7600` | `0.4050` | `0.1000` | `0.2000` | `0.3077` | `non_parametric_sv` | `True` |
| `threshold_calibration_source` | **B3** | `dense_feature_autoencoder_reconstruction_mse` | `0.5544` | `0.4927` | `0.5250` | `0.7400` | `0.4250` | `0.1000` | `0.0667` | `0.1143` | `25830` | `True` |
| `threshold_calibration_source` | **B4-YAMNet** | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `0.5639` | `0.4912` | `0.4950` | `0.5750` | `0.5975` | `0.1000` | `0.0667` | `0.1143` | `199424` | `False` |
| `threshold_calibration_source` | **B4-PANNs** | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `0.5639` | `0.4912` | `0.4950` | `0.5750` | `0.5975` | `0.1000` | `0.0667` | `0.1143` | `1238432` | `False` |
| `threshold_calibration_source` | **B5** | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `0.5611` | `0.5234` | `0.5450` | `0.7000` | `0.4675` | `0.1000` | `0.1000` | `0.1667` | `34019` | `True` |

---

## 3. Window-Level ($K=5$) Temporal Aggregation Ablation (`WP-1.2`, Standardisation = `none`)

| Method ID | Aggregation | Selection Overall AUC | Selection pAUC@0.10 | Selection Sec `02` AUC | Calibration Overall AUC | Calibration pAUC@0.10 | Calibration Sec `02` AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_features_ledoit_wolf_mahalanobis_sq` | `mean` | `0.6306` | `0.5482` | `0.6550` | `0.5936` | `0.5073` | `0.4975` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `max` | `0.5911` | `0.5015` | `0.6200` | `0.5817` | `0.5058` | `0.5375` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `top_2_mean` | `0.6006` | `0.5132` | `0.6350` | `0.5850` | `0.5058` | `0.5250` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `top_3_mean` | `0.6161` | `0.5263` | `0.6375` | `0.5883` | `0.5058` | `0.5225` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `percentile_80` | `0.6186` | `0.5365` | `0.6350` | `0.5831` | `0.5000` | `0.5025` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `percentile_90` | `0.5969` | `0.5058` | `0.6275` | `0.5847` | `0.5044` | `0.5275` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `trimmed_mean` | `0.6547` | `0.5775` | `0.6750` | `0.5808` | `0.5058` | `0.4575` |
| `dense_feature_autoencoder_reconstruction_mse` | `mean` | `0.6186` | `0.5102` | `0.6600` | `0.5544` | `0.4927` | `0.4250` |
| `dense_feature_autoencoder_reconstruction_mse` | `max` | `0.5822` | `0.5146` | `0.6075` | `0.5558` | `0.5044` | `0.5000` |
| `dense_feature_autoencoder_reconstruction_mse` | `top_2_mean` | `0.5928` | `0.5058` | `0.6200` | `0.5539` | `0.5029` | `0.4575` |
| `dense_feature_autoencoder_reconstruction_mse` | `top_3_mean` | `0.6061` | `0.5117` | `0.6425` | `0.5536` | `0.5029` | `0.4450` |
| `dense_feature_autoencoder_reconstruction_mse` | `percentile_80` | `0.6086` | `0.5146` | `0.6500` | `0.5494` | `0.5015` | `0.4325` |
| `dense_feature_autoencoder_reconstruction_mse` | `percentile_90` | `0.5886` | `0.5102` | `0.6175` | `0.5544` | `0.5029` | `0.4550` |
| `dense_feature_autoencoder_reconstruction_mse` | `trimmed_mean` | `0.6439` | `0.5629` | `0.6850` | `0.5347` | `0.4912` | `0.3625` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `mean` | `0.4486` | `0.5029` | `0.6025` | `0.4847` | `0.5029` | `0.5225` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `max` | `0.4617` | `0.4971` | `0.5950` | `0.4942` | `0.4868` | `0.6275` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `top_2_mean` | `0.4644` | `0.4971` | `0.6025` | `0.4742` | `0.4883` | `0.5875` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `top_3_mean` | `0.4508` | `0.4942` | `0.5975` | `0.4831` | `0.4927` | `0.5825` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `percentile_80` | `0.4681` | `0.4985` | `0.6075` | `0.4683` | `0.5000` | `0.5650` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `percentile_90` | `0.4639` | `0.4942` | `0.6050` | `0.4764` | `0.4883` | `0.5975` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `trimmed_mean` | `0.4483` | `0.5058` | `0.6325` | `0.4747` | `0.5175` | `0.5050` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `mean` | `0.5600` | `0.5424` | `0.6250` | `0.5639` | `0.4912` | `0.5975` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `max` | `0.5397` | `0.4956` | `0.5975` | `0.5264` | `0.4898` | `0.5650` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `top_2_mean` | `0.5378` | `0.5088` | `0.6025` | `0.5450` | `0.4868` | `0.5875` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `top_3_mean` | `0.5456` | `0.5263` | `0.6100` | `0.5583` | `0.4942` | `0.6025` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `percentile_80` | `0.5392` | `0.5263` | `0.6125` | `0.5578` | `0.4956` | `0.5950` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `percentile_90` | `0.5386` | `0.5044` | `0.6050` | `0.5392` | `0.4883` | `0.5800` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `trimmed_mean` | `0.5608` | `0.5453` | `0.6150` | `0.5697` | `0.5029` | `0.6100` |

---

## 4. `ADR-001` Score Standardisation Fit-Role Comparison (`model_train_source_normal` $n=900$/sec vs `threshold_calibration_source` $n=20$/sec)

| Method ID | Mode | Fit Role ($n$/sec) | Selection Overall AUC | Selection pAUC@0.10 | Calibration Overall AUC | Calibration pAUC@0.10 | Recall | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_features_ledoit_wolf_mahalanobis_sq` | `none` | `model_train_source_normal` (900/sec) | `0.6306` | `0.5482` | `0.5936` | `0.5073` | `0.1833` | `0.0833` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `zscore` | `model_train_source_normal` (900/sec) | `0.6364` | `0.5482` | `0.6008` | `0.5058` | `0.1833` | `0.1000` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `zscore` | `threshold_calibration_source` (20/sec) | `0.6358` | `0.5439` | `0.6100` | `0.5219` | `0.2167` | `0.1167` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `iqr` | `model_train_source_normal` (900/sec) | `0.6333` | `0.5482` | `0.5967` | `0.5029` | `0.1833` | `0.0833` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `iqr` | `threshold_calibration_source` (20/sec) | `0.6314` | `0.5439` | `0.6200` | `0.5175` | `0.2667` | `0.1167` |
| `dense_feature_autoencoder_reconstruction_mse` | `none` | `model_train_source_normal` (900/sec) | `0.6186` | `0.5102` | `0.5544` | `0.4927` | `0.1500` | `0.0833` |
| `dense_feature_autoencoder_reconstruction_mse` | `zscore` | `model_train_source_normal` (900/sec) | `0.6306` | `0.5249` | `0.5617` | `0.4942` | `0.1167` | `0.0500` |
| `dense_feature_autoencoder_reconstruction_mse` | `zscore` | `threshold_calibration_source` (20/sec) | `0.6181` | `0.5205` | `0.5711` | `0.5058` | `0.2833` | `0.1500` |
| `dense_feature_autoencoder_reconstruction_mse` | `iqr` | `model_train_source_normal` (900/sec) | `0.6256` | `0.5336` | `0.5592` | `0.4956` | `0.1333` | `0.0500` |
| `dense_feature_autoencoder_reconstruction_mse` | `iqr` | `threshold_calibration_source` (20/sec) | `0.6111` | `0.5424` | `0.5731` | `0.5073` | `0.2000` | `0.1333` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `none` | `model_train_source_normal` (900/sec) | `0.4486` | `0.5029` | `0.4847` | `0.5029` | `0.0667` | `0.0833` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `zscore` | `model_train_source_normal` (900/sec) | `0.4481` | `0.5044` | `0.4861` | `0.5044` | `0.0833` | `0.0667` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `zscore` | `threshold_calibration_source` (20/sec) | `0.4325` | `0.4912` | `0.4819` | `0.5000` | `0.0500` | `0.0667` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `iqr` | `model_train_source_normal` (900/sec) | `0.4483` | `0.5073` | `0.4856` | `0.5044` | `0.0833` | `0.0833` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `iqr` | `threshold_calibration_source` (20/sec) | `0.4419` | `0.4927` | `0.4817` | `0.4971` | `0.0500` | `0.0667` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `none` | `model_train_source_normal` (900/sec) | `0.5600` | `0.5424` | `0.5639` | `0.4912` | `0.1500` | `0.0500` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `zscore` | `model_train_source_normal` (900/sec) | `0.5583` | `0.5409` | `0.5606` | `0.4942` | `0.1500` | `0.0667` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `zscore` | `threshold_calibration_source` (20/sec) | `0.5658` | `0.5409` | `0.5614` | `0.4971` | `0.1667` | `0.0833` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `iqr` | `model_train_source_normal` (900/sec) | `0.5594` | `0.5424` | `0.5622` | `0.4898` | `0.1333` | `0.0500` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `iqr` | `threshold_calibration_source` (20/sec) | `0.5617` | `0.5424` | `0.5603` | `0.5015` | `0.1667` | `0.0667` |

---

## 5. Section `02` Window-Level Transient vs. Stationary Anomaly Diagnostic

| Method ID | Section | Normal Mean-of-Means | Anomaly Mean-of-Means | Normal Max/Mean Ratio | Anomaly Max/Mean Ratio | Disjoint Window AUC | Recording Mean AUC | Recording Max AUC | Recording Trimmed-Mean AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_features_ledoit_wolf_mahalanobis_sq` | `00` | `136.5454` | `146.4426` | `1.3600` | `1.1863` | `0.5520` | `0.5262` | `0.5025` | `0.5462` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `01` | `146.1634` | `227.1284` | `1.3352` | `1.2941` | `0.7606` | `0.7587` | `0.7063` | `0.7656` |
| `all_features_ledoit_wolf_mahalanobis_sq` | `02` | `141.8882` | `173.9735` | `1.2938` | `1.3601` | `0.5551` | `0.5725` | `0.5725` | `0.5688` |
| `dense_feature_autoencoder_reconstruction_mse` | `00` | `0.2359` | `0.2724` | `1.4435` | `1.2929` | `0.5612` | `0.5306` | `0.5175` | `0.5513` |
| `dense_feature_autoencoder_reconstruction_mse` | `01` | `0.2985` | `0.4568` | `1.3892` | `1.4345` | `0.6906` | `0.6956` | `0.6438` | `0.6937` |
| `dense_feature_autoencoder_reconstruction_mse` | `02` | `0.2531` | `0.2720` | `1.3485` | `1.4357` | `0.5195` | `0.5462` | `0.5519` | `0.5300` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `00` | `132.8596` | `128.2437` | `1.2047` | `1.1947` | `0.4474` | `0.3981` | `0.4281` | `0.3912` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `01` | `134.0187` | `129.9125` | `1.1982` | `1.1796` | `0.4476` | `0.4194` | `0.4131` | `0.4188` |
| `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `02` | `128.0713` | `132.8348` | `1.1899` | `1.2083` | `0.5471` | `0.5681` | `0.6069` | `0.5631` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `00` | `145.8657` | `138.6406` | `1.3389` | `1.2394` | `0.5080` | `0.4844` | `0.4831` | `0.4906` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `01` | `135.4734` | `151.8162` | `1.3061` | `1.2107` | `0.5806` | `0.5550` | `0.5081` | `0.5800` |
| `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `02` | `133.5801` | `159.6732` | `1.3111` | `1.3208` | `0.5916` | `0.6138` | `0.5906` | `0.6106` |

---

## 6. Key Paired Stratified Bootstrap Contrasts (5,000 Replicates, 95% CI)

| Contrast Family | Split Role | Scope | Candidate | Reference | Metric | $\Delta$ | 95% CI | Excludes 0 |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:max:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0394` | `[ -0.0708, -0.0086 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `all_features_ledoit_wolf_mahalanobis_sq:max:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0350` | `[ -0.0850, +0.0100 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0300` | `[ -0.0517, -0.0081 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `all_features_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0200` | `[ -0.0600, +0.0125 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0144` | `[ -0.0303, +0.0008 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `all_features_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0175` | `[ -0.0525, +0.0075 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0336` | `[ -0.0597, -0.0092 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `all_features_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0275` | `[ -0.0775, +0.0100 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0242` | `[ -0.0028, +0.0570 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `all_features_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0200` | `[ -0.0200, +0.0875 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `all_features_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=threshold_calibration_source` | `roc_auc` | `+0.0006` | `[ -0.0186, +0.0189 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0058` | `[ -0.0036, +0.0158 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `all_features_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=threshold_calibration_source` | `roc_auc` | `+0.0019` | `[ -0.0167, +0.0192 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `all_features_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `all_features_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0028` | `[ -0.0064, +0.0117 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:max:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0364` | `[ -0.0686, -0.0094 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `dense_feature_autoencoder_reconstruction_mse:max:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0525` | `[ -0.1200, -0.0025 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:top_2_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0258` | `[ -0.0472, -0.0083 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `dense_feature_autoencoder_reconstruction_mse:top_2_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0400` | `[ -0.0900, -0.0050 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:top_3_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0125` | `[ -0.0247, -0.0006 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `dense_feature_autoencoder_reconstruction_mse:top_3_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0175` | `[ -0.0525, +0.0100 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:percentile_90:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0300` | `[ -0.0522, -0.0094 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `dense_feature_autoencoder_reconstruction_mse:percentile_90:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `-0.0425` | `[ -0.0950, -0.0025 ]` | `True` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:trimmed_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `+0.0253` | `[ -0.0017, +0.0619 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `dense_feature_autoencoder_reconstruction_mse:trimmed_mean:none` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `+0.0250` | `[ -0.0150, +0.0675 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:mean:zscore:fit=model_train_source_normal` | `dense_feature_autoencoder_reconstruction_mse:mean:zscore:fit=threshold_calibration_source` | `roc_auc` | `+0.0125` | `[ -0.0036, +0.0294 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:mean:zscore:fit=model_train_source_normal` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `+0.0119` | `[ -0.0006, +0.0247 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:mean:iqr:fit=model_train_source_normal` | `dense_feature_autoencoder_reconstruction_mse:mean:iqr:fit=threshold_calibration_source` | `roc_auc` | `+0.0144` | `[ -0.0067, +0.0347 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `dense_feature_autoencoder_reconstruction_mse:mean:iqr:fit=model_train_source_normal` | `dense_feature_autoencoder_reconstruction_mse:mean:none` | `roc_auc` | `+0.0069` | `[ -0.0056, +0.0192 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:max:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0131` | `[ -0.0442, +0.0717 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:max:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0075` | `[ -0.0900, +0.0750 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0158` | `[ -0.0233, +0.0564 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0000` | `[ -0.0650, +0.0675 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0022` | `[ -0.0267, +0.0322 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0050` | `[ -0.0725, +0.0675 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0153` | `[ -0.0289, +0.0597 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0025` | `[ -0.0650, +0.0750 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0003` | `[ -0.0294, +0.0297 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0300` | `[ -0.0275, +0.0975 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=threshold_calibration_source` | `roc_auc` | `+0.0156` | `[ +0.0003, +0.0300 ]` | `True` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0006` | `[ -0.0083, +0.0069 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=threshold_calibration_source` | `roc_auc` | `+0.0064` | `[ -0.0097, +0.0217 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0003` | `[ -0.0117, +0.0103 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:max:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0203` | `[ -0.0514, +0.0128 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:max:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0275` | `[ -0.0850, +0.0225 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0222` | `[ -0.0467, +0.0000 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:top_2_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0225` | `[ -0.0600, +0.0100 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0144` | `[ -0.0303, +0.0014 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:top_3_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0150` | `[ -0.0450, +0.0050 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0214` | `[ -0.0469, +0.0022 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:percentile_90:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0200` | `[ -0.0600, +0.0150 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `+0.0008` | `[ -0.0211, +0.0264 ]` | `False` |
| `window_aggregation_vs_mean` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:trimmed_mean:none` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0100` | `[ -0.0475, +0.0225 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=threshold_calibration_source` | `roc_auc` | `-0.0075` | `[ -0.0233, +0.0078 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:zscore:fit=model_train_source_normal` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0017` | `[ -0.0064, +0.0028 ]` | `False` |
| `standardizer_fit_role_train900_vs_cal20` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=threshold_calibration_source` | `roc_auc` | `-0.0022` | `[ -0.0258, +0.0208 ]` | `False` |
| `standardization_vs_none_train900` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:iqr:fit=model_train_source_normal` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq:mean:none` | `roc_auc` | `-0.0006` | `[ -0.0069, +0.0056 ]` | `False` |
| `b4_vs_b5_compact_cnn` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.1806` | `[ -0.2883, -0.0708 ]` | `True` |
| `b4_vs_b1_mahalanobis` | `model_selection_source` | `overall` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `all_features_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.1819` | `[ -0.2831, -0.0828 ]` | `True` |
| `b4_vs_b5_compact_cnn` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0800` | `[ -0.2700, +0.1075 ]` | `False` |
| `b4_vs_b1_mahalanobis` | `model_selection_source` | `02` | `b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq` | `all_features_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0525` | `[ -0.2450, +0.1275 ]` | `False` |
| `b4_vs_b5_compact_cnn` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0692` | `[ -0.1483, +0.0094 ]` | `False` |
| `b4_vs_b1_mahalanobis` | `model_selection_source` | `overall` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `all_features_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0706` | `[ -0.1364, -0.0022 ]` | `True` |
| `b4_vs_b5_compact_cnn` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0575` | `[ -0.2150, +0.0925 ]` | `False` |
| `b4_vs_b1_mahalanobis` | `model_selection_source` | `02` | `b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq` | `all_features_ledoit_wolf_mahalanobis_sq` | `roc_auc` | `-0.0300` | `[ -0.1601, +0.1050 ]` | `False` |
