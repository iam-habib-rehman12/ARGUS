# Compact CNN B5 protocol

## Purpose and claim boundary

B5 asks whether a small learned time-frequency encoder provides a useful
normal representation under the same governed evaluator as the simpler
baselines. It is the architecture control for the later proposed model: B5
contains no noise augmentation, SpecAugment, Mixup, domain balancing,
consistency loss, adversarial alignment or ArcFace margin.

The encoder outputs an embedding and an anomaly score. It does not output a
fault class. Day 22 is synthetic software verification only; it cannot show
that the model detects pump anomalies, transfers to a target domain, resists
noise or runs efficiently on an edge device.

## Prospectively frozen input and normalization

- input: the accepted `198 x 64` absolute-power log-mel matrix;
- tensor order: batch, one channel, time, mel;
- storage/training dtype: float32;
- normalization: one mean and population standard deviation per mel bin;
- fit source: `model_train_source_normal` windows only;
- zero-scale fallback: `1.0`, counted and reported;
- normal-validation, model-selection, calibration, target and final roles do
  not fit normalization.

Day 22 generates synthetic matrices of the same shape and fits only their
synthetic-normal training statistics. It never opens the Day 21 cache.

## Prospectively frozen encoder

The CPU PyTorch model contains:

1. a `3 x 3`, stride-two, 1-to-16 convolution;
2. six depthwise-separable `3 x 3`/`1 x 1` blocks with output widths
   `24, 32, 48, 64, 96, 128`;
3. spatial strides `1, 2, 1, 2, 1, 2` after the stem;
4. batch normalization and ReLU6 after convolution operations;
5. global adaptive average pooling;
6. a linear 128-dimensional pre-classifier embedding;
7. a three-class linear section-identity head for sections 00, 01 and 02.

The implementation contains 45,131 trainable parameters, far below the PSD's
five-million-parameter planning ceiling. That count does not prove edge
fitness; latency, RAM, export parity and quantisation remain separate later
measurements.

## Frozen normal-only objective and schedule

Only source-normal training windows may update B5. Their existing section
identities supply a three-class cross-entropy pretext objective. The model uses
AdamW, learning rate `0.001`, weight decay `0.0001`, beta values `0.9/0.999`,
batch size 64, 12 fixed epochs, seed `22082026`, one CPU thread and PyTorch
deterministic algorithms. There is no early stopping, scheduler, gradient
clipping, architecture search, epoch search or seed selection.

The smaller synthetic fixture uses batches of 12 so every class is exercised
repeatedly while retaining the same fixed 12 epochs. This execution detail is
declared in the Day 22 configuration and is not the future dataset schedule.

## Frozen embedding score

After encoder training, B5 fits one Ledoit-Wolf covariance reference per
section using training-normal embeddings only. A window's score is its squared
Mahalanobis distance to the known configured section reference. Five window
scores will later be averaged to one recording score. The operating threshold
may be fitted only from normal `threshold_calibration_source` recording scores.

This score reuses a prospectively declared covariance method rather than
searching among distances after seeing B5 anomalies. Alternative scores belong
to a separately frozen H4 experiment and cannot silently replace B5.

## Day 22 synthetic software gate

The fixture creates obvious synthetic time-frequency patterns for three
sections, plus an artificial shifted band. It trains the complete encoder
twice and requires exact repeated model fingerprints, loss curves, embeddings,
section references and scores. It also verifies finite gradients/parameters,
input shape, training-only normalization, fixed epochs and the parameter cap.

Synthetic classification or ROC-AUC values are known-answer software checks.
The artificial band is not a machine fault, a realistic noise source or a
domain-generalisation test.

## Runtime decision

The verified student runtime is Python 3.12.10 with NumPy 2.3.5,
scikit-learn 1.9.0 and CPU PyTorch 2.7.1+cpu. The initially tested official
PyTorch 2.12.1 CPU wheel was rejected by Windows Smart App Control with error
4551 while loading an unsigned DLL. Security controls were not disabled.
PyTorch 2.7.1+cpu loaded and passed the complete gate, so it is the frozen
working dependency until a controlled environment migration is justified. Its
complete environment is pinned separately in
`requirements-day22-cnn-lock.txt`; the historical Day 14 requirements remain
unchanged and independently replayable.

## Next gate

After a committed-builder replay accepts Day 22, the exact configuration may
load only the hash-pinned Day 21 source-development cache. The dataset run must
fit normalization and the encoder from `model_train_source_normal`, preserve
recording lineage, score only permitted source-development roles, and retain a
negative result unchanged. Noise/DG methods and protected roles remain closed.
