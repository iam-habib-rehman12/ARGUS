# Fine-tuning the pretrained PANNs embedding layer

The earlier source-development comparison used random initialization as a control for the contribution of AudioSet pretraining. The other two arms froze the published weights. PCA learned a separate projection and left the encoder weights frozen. This experiment initializes the 1,024-by-1,024 embedding layer from the published checkpoint and updates its weights and bias directly. The convolutional trunk and audio frontend stay frozen. [Earlier results](panns_source_comparison.md#results-on-2026-12-03)

The fixed recipe uses five Adam epochs at a learning rate of `0.0001`. It assigns each normal training window to its known pump section using cosine similarity to section prototypes computed from the original embeddings. A second term penalizes movement away from those original embeddings. This supplies a training signal using normal audio and limits how much the adapted embeddings drift. The training objective is a proxy. Its value does not measure anomaly ranking. [Recipe](../configs/experiments/panns_section_adaptation_v1.toml)

## Generated training check

The software check started from the exact AudioSet checkpoint, updated 1,049,600 parameters using 72 generated training windows and reduced the objective from 0.982370 to 0.979783. The original encoder remained byte-identical. Both arms used the existing scoring and calibration code on separate generated inputs. [Generated report](../results/experiments/panns_section_adaptation_v1/generated_report.json)

Use the pinned CPU environment from the [PANNs setup](panns_mobilenetv1_smoke.md#reproduction-on-windows). With the package overlay active, run the following from the repository root.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/run_panns_section_adaptation_smoke.py
```

## Approved source-development comparison

Habib reported supervisor approval for one source-only fine-tuning run on 2026-12-03. It uses the 2,700 training-normal parents in the admitted catalog and the existing five-window, mean-score and section-wise shrinkage Mahalanobis protocol. The launcher fits its threshold on the same 60 calibration normals and saves and restores the fitted state before scoring the same 120 source-development recordings. Compare with the saved frozen pretrained arm, B1 and clean B5. Advancement requires higher ROC-AUC and standardized pAUC@0.10 than frozen PANNs while observed macro false positives stay at or below 10%. Treat differences as descriptive on this reused development panel. [Fine-tuning approval](audits/panns_section_adaptation_v1/approval.json)

With the same package overlay active, use the following command. The launcher reserves a new output directory so a later invocation cannot overwrite the run.

```powershell
.\.venv-recovery\Scripts\python.exe -u -B scripts/run_panns_section_adaptation.py
```

## Measured result on 2026-12-03

The adapted model trained on 13,500 windows from 2,700 source-training normals. The five-epoch training objective fell from 1.078821 to 1.066374. The launcher saved and restored the adapted layer, section references and calibrated threshold before opening selection audio. The original AudioSet network state remained byte-identical. [Measured summary](../results/experiments/panns_section_adaptation_v1/source_summary.json) · [Full report](../outputs/panns_section_adaptation_v1/report.json)

| Method | Macro ROC-AUC | Macro standardized pAUC@0.10 | Observed FPR | Recall |
| --- | ---: | ---: | ---: | ---: |
| Frozen pretrained PANNs | 0.6108 | 0.5746 | 8.33% | 18.33% |
| PANNs with fine-tuned embedding layer | 0.6100 | 0.5746 | 8.33% | 16.67% |
| B1 handcrafted OCSVM | 0.5925 | 0.5833 | 3.33% | 23.33% |
| Clean B5 | 0.6475 | 0.5819 | 15.56% | 36.11% |

Fine-tuning met the observed 10% FPR cap. It tied frozen PANNs on pAUC in every section, slightly reduced macro ROC-AUC and detected one fewer anomaly at the fitted threshold. It failed the advancement rule. B1 leads on pAUC and observed false positives, and clean B5 leads on ROC-AUC and recall among these four methods. These results cover the fixed clean source-development panel. [Frozen state](../outputs/panns_section_adaptation_v1/frozen_state.npz)
