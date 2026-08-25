# Day 22 review — frozen compact CNN software gate

- Date: 2026-08-25 (Asia/Karachi)
- Gate: implementation complete; committed-builder acceptance pending
- Issue: `ARGUS-028`
- Experiment: `day22-compact-cnn-synthetic-smoke-v1`

## Question → experiment → evidence → conclusion

**Question.** Does one prospectively frozen compact 2D CNN execute
deterministically from normalization through training, embedding and anomaly
scoring before any Day 21 cache or MIMII result is examined?

**Experiment.** Day 22 froze B5 as a 45,131-parameter depthwise-separable CNN
over `1 x 198 x 64` log-mel tensors. It uses training-normal per-mel
standardization, a 128-dimensional embedding, normal-only three-section
identity cross-entropy, AdamW, 12 fixed epochs and seed 22082026. It contains
no robustness or domain-generalisation component. A Ledoit-Wolf covariance
reference is fitted per known section from training-normal embeddings, and
squared Mahalanobis distance is the window anomaly score.

The gate generated 72 synthetic normal training tensors, 24 held-out synthetic
normal tensors and 24 tensors with an artificial shifted frequency band. The
complete model was trained twice. Every learned state array, loss curve,
embedding, covariance reference and score was compared exactly.

**Evidence.** Both runs produced model fingerprint
`1340c415a2e8947d80dc81f5d48a40a76ce021269dd16eba28756bb4483033f1`
and reference fingerprint
`807ac6f68c9af28e68bc679d88fb76e91af5996c342dad9574f95ea3f6704acc`.
Cross-entropy decreased from 1.080023 to 0.001480 and the deliberately simple
synthetic training accuracy was 1.0. Synthetic shifted scores averaged
44.142953 times the held-out normal mean and synthetic ROC-AUC was 1.0.

Those high synthetic figures are expected because the fixture was designed to
be obvious. They are software known answers, not pump anomaly-detection
metrics and not evidence that B5 improves on B1-B3.

**Conclusion.** The frozen B5 implementation is internally consistent,
deterministic in the verified runtime, numerically finite and ready for a
committed-builder replay. Dataset training is not yet authorised. After the
replay, the unchanged contract may be composed with the hash-pinned Day 21
source-development cache.

## Runtime compatibility evidence

The official CPU PyTorch 2.12.1 wheel installed but Windows Smart App Control
blocked `torch_global_deps.dll` with error 4551. The security policy was not
disabled or bypassed. The official, older CPU PyTorch 2.7.1 wheel loaded
successfully and passed the focused and complete gates, so the project now pins
`2.7.1+cpu`. CUDA, torchaudio, torchvision and ONNX were not installed.

## Acceptance checks

- [x] architecture, normalization, objective, optimizer, epochs, seed and score were frozen before dataset access;
- [x] input shape is exactly `1 x 198 x 64` and embedding width is 128;
- [x] parameter count is 45,131 and below the planning ceiling;
- [x] normalization used synthetic normal training tensors only;
- [x] gradients, parameters, losses, embeddings, references and scores are finite;
- [x] two runs produced exact fingerprints, embeddings and scores;
- [x] fixed 12 epochs completed and loss decreased;
- [x] configuration mutations and protected permissions are rejected by tests;
- [x] no manifest, audio, Day 21 cache, dataset normalizer, threshold or MIMII metric was accessed;
- [x] no normal-validation, target, final, augmentation, DG or edge claim entered the gate;
- [ ] committed-builder replay, full test suite and repository policy acceptance.

## Pre-commit artifact identity

| Artifact | SHA-256 |
|---|---|
| `report.json` | `041a567962d7891008ea35ac95d37436632b4511da0eb1310ee2fe18d11fe4a2` |

The report records no unexpected dirty path and preserves the unrelated user
`LICENSE` modification separately. It correctly records that the current Git
commit does not yet contain the six Day 22 builder files.

## What this does not prove

Day 22 does not establish MIMII ROC-AUC or pAUC, source-target generalisation,
noise robustness, threshold behaviour, false alarms, model superiority, edge
latency, exportability or local-machine performance. No synthetic pattern is a
verified machine fault.

## Next gate

Commit only the Day 22 paths, replay the unchanged synthetic gate from that
commit, and require identical scientific identities. Only then define the
source-development B5 dataset run. Noise augmentation, ArcFace, DANN, target
access, final testing, ONNX, Raspberry Pi and dashboard work remain blocked.
