# Normal-only dense autoencoder protocol

## Purpose and claim boundary

B3 asks whether a learned reconstruction function gives useful anomaly scores
beyond the frozen statistical and OCSVM baselines. The first implementation is
a small dense autoencoder over the existing 166-value window feature vector.
It is not a convolutional spectrogram model, proposed compact CNN, edge model,
fault classifier or research contribution by itself.

The model learns to reconstruct normal training vectors. At inference, a large
mean squared reconstruction error indicates that a vector is less consistent
with the learned normal representation. This is an anomaly score, not a fault
label.

## Prospectively frozen model

- input and reconstruction target: the same 166 training-standardised values;
- hidden widths: `64 → 16 → 64` with a 16-value bottleneck;
- hidden activation: ReLU; output: identity;
- one model per reviewed section;
- optimizer: Adam, learning rate 0.001, L2 coefficient 0.0001;
- batch size: 256; shuffled deterministically;
- 50 fixed epochs, no early stopping and no warm start;
- base seed: `18082026`, with fixed section offsets 0, 1 and 2;
- window score: mean squared reconstruction error in standardised space;
- future recording score: arithmetic mean of exactly five window scores.

The scikit-learn multi-output regressor receives the standardised input matrix
as both `X` and `y`, so its output width is 166. All standardisation statistics
must be fitted from `model_train_source_normal` only. A zero training scale is
replaced by 1.0 and recorded rather than silently dropping a feature.

No architecture, optimizer, epoch, feature or seed search is permitted for
this baseline. If B3 is weak, that negative result remains evidence; Day 19
cannot redesign B3 after viewing its development anomalies.

## Day 18 software gate

Day 18 uses only deterministic synthetic arrays. Normal vectors lie near an
artificial low-dimensional manifold; shifted vectors are deliberately moved
away from it. Passing this check proves only that:

1. training and scoring execute with the reviewed runtime;
2. fixed seeds reproduce weights, loss curves and scores;
3. scaler statistics and reconstruction errors are finite;
4. a deliberately shifted synthetic example receives a larger score;
5. model weights and training evidence can be fingerprinted.

It does not estimate MIMII performance. The synthetic shift is a software
fixture, not a verified machine fault or noise model.

## Day 19 gate

Only after Day 18 is committed and replayed may Day 19 load the hash-pinned Day
12 development feature cache. Day 19 must train from source-normal model-fit
windows only, fit its threshold from calibration-normal recordings only, and
retain all development outcomes without architecture or seed selection.
Normal-validation, target-adaptation and final-test roles remain prohibited.
