# Day 18 review — normal-only autoencoder software gate

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-024`
- Experiment: `day18-autoencoder-synthetic-smoke-v1`

## Question → experiment → evidence → conclusion

**Question.** Does the prospectively frozen B3 feature-autoencoder training and
scoring core execute deterministically and assign larger reconstruction error
to deliberately shifted synthetic vectors before any dataset evaluation?

**Experiment.** Day 18 froze a `166 → 64 → 16 → 64 → 166` dense network with
23,606 trainable parameters. It uses training-normal population
standardisation, ReLU hidden layers, an identity output, Adam, batch size 256,
learning rate 0.001, L2 coefficient 0.0001, 50 fixed epochs and seed 18082125.
The input is also the reconstruction target. The window anomaly score is mean
squared reconstruction error in standardised feature space.

The executable gate generated 512 synthetic normal training vectors near an
artificial eight-dimensional manifold, 128 held-out synthetic normal vectors
and 128 deliberately shifted vectors. It trained the model twice with identical
inputs and seeds and compared every learned-array fingerprint and score byte.

**Evidence.** Both runs produced the same model fingerprint, loss-curve hash
and diagnostic scores. Training completed all 50 epochs; half-squared-error
loss decreased from 0.532753 to 0.016660. Mean reconstruction MSE was 0.038481
for held-out synthetic normal vectors and 1.522533 for shifted vectors, a ratio
of 39.5663. The synthetic software-check ROC-AUC was 1.0.

**Conclusion.** The B3 training, reconstruction scoring and reproducibility
machinery pass the software gate. The large synthetic separation is expected
because the fixture was intentionally shifted; it says nothing about pump
anomalies, target domains or final performance. Day 19 may now run the exact
frozen architecture on permitted source-development features without changing
the model after seeing results.

## Acceptance checks

- [x] architecture, optimizer, epochs, score and seeds were fixed before running;
- [x] the scaler was fitted from synthetic normal training vectors only;
- [x] every learned weight, bias, scaler and loss curve has a SHA-256 identity;
- [x] repeated training produced exact model fingerprints and score bytes;
- [x] all 23,606 parameters, losses, reconstructions and scores were finite;
- [x] the deliberately shifted fixture exceeded the prospective software thresholds;
- [x] tests reject architecture search, early stopping and protected-data permissions;
- [x] no manifest, audio, feature cache, threshold or MIMII metric was accessed;
- [x] no convolutional, edge-readiness or benchmark-performance claim is made.

## Final committed-run artifact identity

| Artifact | SHA-256 |
|---|---|
| `report.json` | `c4cfc721d26c97d89a31a3ca8f9facafa7228be1191769844d4205de1d636447` |

The model fingerprint is
`c0eecd7ed27ce311b44665b3da83aa1640b94800d5d71a3001c8e5d579f58b46` and
the loss-curve hash is
`483ed68af5b3f00858ff25029b90277165787dc8d1d9e5be0fd04c41afaec920`.

## What this does not prove

This is synthetic software verification only. The artificial shift is neither
a verified fault nor a realistic noise model. It does not establish MIMII
ROC-AUC, pAUC, false-alarm behaviour, source-target generalisation, training
seed stability, edge suitability or superiority to B1/B2.

The accepted report records builder commit
`6934e800eab371991233a978dd45c0d3259fd974`, verifies that all five builder
files match that commit, and records no unexpected dirty paths. The unrelated
user `LICENSE` modification remained preserved and excluded. Day 19 must use
the frozen architecture and may access only the hash-pinned source-development
cache and its already approved roles.
