# Project definition of done

- Registered team: three students
- Technical lead and current primary implementer: Habib
- Version: 2.0
- Original acceptance: 2026-08-17
- PSD v2.1 alignment: 2026-08-20

## Any task is done only when

1. The PSD or issue tracker identifies its scope and acceptance condition.
2. The required artifact exists at a stable repository path.
3. Automated tests pass where the task is testable.
4. At least one negative or failure-path check exists for validity-critical code.
5. Assumptions, unknowns, failures, and exclusions are documented.
6. The artifact records relevant source, configuration, and version provenance.
7. The diff has been reviewed in a separate pass from implementation; a
   non-author review is required where this document or the PSD requires it.
8. The work is committed and the working tree is clean.
9. The issue tracker records the evidence and resulting status.

## Research experiment is done only when

- the question, hypothesis, and single changed factor are declared;
- dataset, manifest, split, preprocessing, and configuration hashes are saved;
- seed and Git commit are saved;
- model fitting, normalization, augmentation, hyperparameter, and threshold data
  roles are explicit;
- per-recording scores are retained;
- source and target metrics are reported separately;
- final-test access is recorded;
- failures and negative results are preserved;
- a clean rerun reproduces the result within a declared tolerance.

## Team review and implementation-contingency protocol

The PSD assigns data/evaluation, modelling/research, and edge/systems roles
across the registered three-student team. Habib is the technical lead and
current primary implementer, so an inactive contributor does not silently stop
technical progress. This contingency does not convert self-review into
independent reproduction.

For high-risk split, leakage, metric, final-test, and deployment decisions,
completion additionally requires:

1. automated invariants and deliberately contaminated fixtures;
2. a time-separated self-audit using saved artifacts rather than memory;
3. a Codex review record;
4. review by a non-author team member where available;
5. supervisor review at the gates required by the PSD.

Self-review must never be labelled independent reproduction.
Every principal final result requires reproduction by a non-author team member
unless the supervisor explicitly approves and records another independent
review arrangement.

## Day 1 governance alignment is done when

- charter v1.0 is committed with a matching SHA-256;
- PSD v2.1 fixes the submitted official title and August 2026-May 2027 horizon;
- the decision log exists;
- `essential`, `research`, `product`, and `stretch` labels exist in the issue
  tracker;
- the three-student delivery model, Habib's technical-lead contingency and the
  unresolved supervisor-confirmation action are represented honestly;
- smoke tests pass;
- the Day 1 commit leaves a clean working tree.

## Day 3 dataset acquisition is done when

- available storage is measured before acquisition;
- the official source object, exact size, and published checksum are pinned;
- the final archive exists only after exact size and published MD5 pass;
- a local SHA-256 is recorded;
- ZIP safety, CRC, staged extraction, file count, and byte total checks pass;
- a portable archive-level receipt exists without personal absolute paths;
- raw archive and audio bytes remain untracked;
- failure-path tests pass and acquisition incidents are documented;
- no recording manifest, split, preprocessing, or model work is claimed.

## Day 4 per-recording manifest is done when

- exactly one row exists for every file recorded by the Day 3 receipt;
- total represented file bytes equal the receipt's extracted byte total;
- every row has a stable path ID, relative path, raw filename, byte size,
  content SHA-256, and archive SHA-256 lineage;
- official core filename fields are validated and unsupported semantics remain
  raw text or `unknown`;
- relative paths and stable file IDs are unique and deterministic;
- a second complete build produces an identical CSV SHA-256;
- the portable metadata record pins builder/config hashes and scope guards;
- negative tests reject malformed names, path/domain conflicts, receipt
  mismatches, and archive-lineage mismatches;
- no audio decode, duplicate interpretation, split, preprocessing, or model
  work is claimed.

## Day 14 reproducibility checkpoint is done when

- the pushed Day 13 commit is replayed from an isolated clean checkout;
- archive, manifest, audit, split, leakage, preprocessing, metric and baseline
  evidence is reconciled to frozen hashes;
- the exact runtime and three environment declarations agree;
- the complete test suite and repository policy pass;
- large local artifacts remain ignored but have verified size/hash evidence;
- any replay incident is recorded without weakening validation;
- target-adaptation and final roles remain inaccessible;
- primary-workspace replay is not mislabelled independent reproduction.

## Day 15 statistical sanity baseline is done when

- primary energy and secondary six-feature methods are declared before result inspection;
- only training-normal windows fit section-specific reference statistics;
- all score rows retain parent recording, role and five-window provenance;
- each threshold is fitted from calibration-normal recordings only;
- exact cache and frozen OCSVM evidence hashes pass;
- ROC-AUC, pAUC and fixed-threshold metrics are reported overall and by section;
- inconsistent or negative results are retained without selecting or tuning a method post hoc;
- normal-validation, target-adaptation and final-test roles remain inaccessible;
- the full tests and repository policy pass.

## Day 16 shrinkage Mahalanobis baseline is done when

- all 166 frozen features and a no-search covariance method are declared before results;
- per-section standardization and covariance fitting use training-normal windows only;
- analytic shrinkage, covariance, precision, mean and scale evidence is finite and hashed;
- recording scores preserve complete five-window parent provenance;
- the operating threshold uses calibration-normal recordings only;
- overall and section ROC-AUC, pAUC and fixed-threshold metrics are retained;
- frozen Day 13–15 comparison inputs pass exact hash checks;
- section heterogeneity and weak low-FPR behaviour are reported without post-hoc tuning;
- protected roles, raw audio and augmentation remain inaccessible;
- a committed-builder rerun, full tests and repository policy pass.

## Day 17 baseline uncertainty audit is done when

- all frozen score and metric inputs pass exact hash checks;
- the four methods contain identical recording identities, roles, sections and labels;
- recording, not window, is the bootstrap unit;
- each replicate is stratified by role, section and class and paired across methods;
- ROC-AUC, standardised pAUC@0.1 and macro-section ROC-AUC intervals are retained;
- point estimates reconcile exactly with the prior frozen metric tables;
- paired differences use the prospectively fixed OCSVM reference and rule;
- inconclusive or negative intervals remain visible without method selection;
- protected roles, raw audio and feature caches remain inaccessible;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 18 autoencoder software gate is done when

- the B3 architecture, training schedule, score and seeds are frozen before dataset use;
- only synthetic normal vectors fit the scaler and reconstruction network;
- all learned arrays, scaler statistics, loss curves and scores are finite;
- identical inputs and seeds reproduce exact model fingerprints and score bytes;
- the fixed epoch count and expected layer shapes are enforced;
- deliberately shifted synthetic vectors pass the prospective software checks;
- parameter count and learned-array hashes are recorded;
- the result is labelled software verification rather than benchmark evidence;
- dataset manifests, audio, caches, thresholds and protected roles remain inaccessible;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 19 autoencoder development baseline is done when

- the accepted Day 18 architecture, optimizer, epochs, features and section seeds remain unchanged;
- each model and scaler fits exactly 4,500 source-normal training windows from one section;
- no raw, normal-validation, target-adaptation or final role is accessible;
- every recording score preserves its parent identity and averages exactly five windows;
- the operating threshold is fitted from calibration-normal recordings only;
- overall and section ROC-AUC, pAUC and fixed-threshold metrics are retained;
- B1/B2/B3 are compared descriptively without winner selection or retuning;
- each section records parameter count, epochs, losses and learned-array fingerprints;
- no pickle, model object, target/final result or edge-readiness claim is committed;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 20 frozen B3 failure analysis is done when

- B1/B2/B3 score and metric files and the accepted B3 report pass exact hashes;
- every method aligns to the same recording-level role, section and label keys;
- regenerated B3 section models reproduce all accepted learned-array identities;
- the Day 19 threshold remains fixed and every TP/TN/FP/FN remains traceable;
- score distributions and all 166 feature residuals are retained by declared groups;
- paired recording intervals cover every declared method/role/estimand comparison;
- negative and inconclusive results remain visible without selecting a method;
- no raw, normal-validation, target, final or fault-type evidence is accessed or inferred;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 21 full 2D log-mel cache is done when

- every feature, waveform, leakage, split, audit and Day 12 source passes its frozen hash;
- exactly 2,940 approved recordings produce 14,700 traceable five-window tensors;
- tensor shape is `198 x 64`, calculation is float64 and local storage is little-endian float32;
- all 128 log-mel summary values per window reconcile with the frozen Day 12 cache;
- 30 deterministic complete-pipeline references reconcile with Day 9;
- float32 error, finite values, byte size, dtype and cache SHA-256 pass their contracts;
- the local lineage table passes derivative inheritance and role authorization;
- no normalization, augmentation, model, threshold, score or protected role is accessed;
- two complete builds reproduce the cache and lineage identities;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 22 compact CNN software gate is done when

- the B5 input, normalization, encoder, embedding, objective, optimizer, schedule, score and seed are frozen before dataset use;
- only synthetic normal log-mel-shaped matrices fit normalization, the encoder and section references;
- the complete input shape, embedding shape and parameter ceiling are code-checked;
- gradients, parameters, losses, embeddings, covariance references and scores are finite;
- identical inputs and seeds reproduce exact model, loss, embedding, reference and score identities;
- deliberately shifted synthetic matrices pass the prospective software checks without being called pump anomalies;
- no architecture, epoch, seed, score, noise or DG selection occurs;
- the Day 21 cache, dataset normalization, threshold and all protected roles remain inaccessible;
- the result is labelled software verification rather than benchmark or edge evidence;
- a committed-builder deterministic rerun, full tests and repository policy pass.

## Day 23 compact CNN source-development baseline is done when

- the accepted Day 21 cache/lineage and Day 22 gate/model pass exact hashes;
- lineage admits only the three declared source-development roles and preserves five-window parents;
- the per-mel normalizer, CNN and section references fit exactly 13,500 source-normal training windows;
- the accepted architecture, optimizer, 12 epochs, seed, embedding and score remain unchanged;
- the threshold fits only 60 calibration-normal recording scores;
- 240 traceable recording scores and eight overall/section metric rows are retained;
- B1-B3/B5 are compared descriptively without winner, significance or final-performance claims;
- no raw audio, augmentation, normal-validation, target, final or edge operation occurs;
- a weak or negative single-seed result remains visible without post-hoc tuning;
- an unchanged committed-builder rerun, full tests and repository policy pass.

## Day 24 B5 uncertainty and frozen-threshold audit is done when

- accepted B1/B2/B3/B5 score, metric and report identities pass exact hashes;
- all four methods align to the same 240 source-development recordings;
- every bootstrap replicate resamples recordings within role/section/label strata and remains paired across methods;
- 5,000 fixed-seed intervals cover pooled ROC-AUC, pAUC and macro-section ROC-AUC;
- B5-minus-B1/B2/B3 section ROC-AUC intervals are retained without cherry-picking;
- all 10 false positives and 97 false negatives at the unchanged B5 threshold remain traceable;
- point estimates and threshold outcomes reconcile with frozen metric tables;
- no model, threshold, score, target, final, fault-type or edge selection occurs;
- negative and inconclusive intervals remain visible;
- an unchanged committed-builder rerun, full tests and repository policy pass.

## Day 25 additive-noise software gate is done when

- the mixing domain, RMS-SNR equation, mean-removal and clipping policy are frozen;
- two generated synthetic clean/noise fixtures reproduce exact array identities;
- all four candidate SNR values are achieved within the declared tolerance;
- deterministic random-SNR draws and repeated float32 mixtures reproduce exactly;
- every output is finite, peak-limited and retains separately measurable clean/noise components;
- at least one mixture exercises shared-gain clipping prevention without changing SNR;
- invalid shapes, lengths, silence, range, non-finite values and unsafe scope mutations fail closed;
- the future environmental-noise source, licence, version and checksum remain explicitly unknown;
- no real dataset augmentation, model training, benchmark metric, target/final access or robustness claim occurs;
- an unchanged committed-builder rerun, full tests and repository policy pass.

## Day 26 environmental-noise source governance is done when

- the official DEMAND record identity, DOI, concept DOI, version, date and creators are exact;
- all and only current official API objects matching `_16k.zip` are selected prospectively;
- all 17 selected names, sizes, MD5 values and URLs reconcile to the official API;
- the 17-object total reconciles to `1,767,129,401` compressed bytes;
- the official prose/API recording-count and licence-field conflicts remain explicit;
- CC BY-SA 3.0 is used only as a conservative project compliance basis, not a legal-resolution claim;
- actual audio properties, local hashes, channel policy and admitted manifest remain unknown;
- no documentation/audio download, extraction, decoding, augmentation, model, metric or protected-role access occurs;
- redistribution remains unauthorized;
- an unchanged committed-builder rerun, full tests and repository policy pass.

## Day 27 DEMAND archive acquisition is done when

- the accepted Day 26 configuration and receipt pass their exact SHA-256 gates;
- all and only the 17 selected official 16 kHz archives are acquired or safely reused;
- every final archive matches its published byte size and MD5, and has a recorded local SHA-256;
- every ZIP member path, case identity and CRC is verified before extraction;
- all 17 archives extract into separate non-overwritten trees;
- every extracted path, size and CRC reconciles with its ZIP member and has a recorded SHA-256;
- compressed and extracted aggregate byte totals reconcile exactly;
- no stale lock, partial archive, segment directory or extraction staging tree remains;
- no waveform decoding, audio-property audit, channel selection, admitted manifest, augmentation, model, metric or protected-role access occurs;
- redistribution remains unauthorized;
- an unchanged committed-builder rerun, full tests and repository policy pass.
