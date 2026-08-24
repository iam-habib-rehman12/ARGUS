# Day 19 autoencoder development protocol

## Research question

Does the frozen B3 normal-only dense feature autoencoder provide useful source
development anomaly ranking and low-false-positive behaviour relative to the
frozen B1 OCSVM and B2 Mahalanobis baselines?

This is a baseline question, not the central domain-generalisation claim.

## Frozen method

Day 19 inherits the accepted Day 18 model without modification:

- feature vector: all 166 frozen Day 9 values per two-second window;
- architecture: `166 → 64 → 16 → 64 → 166`;
- one model per section 00, 01 and 02;
- training-only population mean and standard deviation per section;
- Adam, batch size 256, learning rate 0.001 and L2 coefficient 0.0001;
- exactly 50 epochs, no early stopping or warm start;
- seeds `18082026`, `18082027` and `18082028` for sections 00–02;
- window score: standardised-space reconstruction MSE;
- recording score: arithmetic mean of exactly five window scores.

No architecture, optimizer, epoch, feature or seed search is permitted. Day 18
accepted the training engine before any Day 19 dataset score existed.

## Role permissions

Each section model and scaler use only 4,500 windows from
`model_train_source_normal`. `model_selection_source` is a ranking diagnostic.
The single operating threshold is fitted from normal recording scores in
`threshold_calibration_source`; anomalies in that role are diagnostic only.

Normal-validation, target-adaptation and final-test roles are inaccessible.
No raw audio or feature recomputation is allowed. The exact Day 12 cache and
metadata hashes must pass before training.

## Evidence

The run must retain:

1. model and scaler fingerprints for every section;
2. fixed seed, epoch, parameter, loss and training-window evidence;
3. 240 recording scores with role, section, label, parent hash and five-window provenance;
4. overall and section ROC-AUC, standardised pAUC@0.1 and fixed-threshold metrics;
5. a descriptive table against hash-pinned B1 and B2 metrics;
6. explicit source-development and single-seed limitations.

Model objects remain ignored repository artifacts. Fingerprints prove identity;
the accepted deterministic command regenerates weights from the frozen cache.

## Interpretation rule

All outcomes are retained. A higher point estimate does not establish
superiority because the roles are reused development data and Day 17 showed
wide paired uncertainty among earlier methods. Day 19 cannot change B3 after
viewing errors. A weak or negative result remains valid baseline evidence.
