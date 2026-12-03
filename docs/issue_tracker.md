# Repository-local issue tracker

The canonical machine-readable tracker is `project/issues.json`.

The committed JSON record remains authoritative even when these IDs are later
synchronized with a GitHub tracker. Remote issue state must not silently
replace repository evidence.

## Scope labels

| Label | Meaning |
|---|---|
| `essential` | Mandatory for a valid FYP or research/engineering pipeline. |
| `research` | Controlled empirical work attempted after prerequisite baselines pass. |
| `product` | Prototype support work that is not itself the thesis contribution. |
| `stretch` | Attempt only after the mandatory experiment matrix is complete. |

Every issue has exactly one scope label. Status is independent of scope.

## Daily roadmap records

- `ARGUS-001`: Day 1 governance freeze — done.
- `ARGUS-002`: official MIMII DUE record verification — done as part of the
  initial governance/source-registration work.
- `ARGUS-006`: Day 2 repository and data governance — done after tests and
  commit.
- `ARGUS-007`: Day 3 acquisition and archive checksum verification — done
  after independent receipt reconciliation and tests.
- `ARGUS-008`: Day 4 per-recording metadata manifest — done after receipt
  reconciliation, a deterministic rebuild, tests, and human spreadsheet QA.
- `ARGUS-009`: Day 5 decoded-audio dataset audit — done after complete size/hash
  reconciliation, successful decoding of all 4,209 rows, exact-duplicate
  analysis, a deterministic rerun, and deliberate-failure tests.

- `ARGUS-010`: renewed PSD through May 2027 — done.
- `ARGUS-011`: confirm registered team role mapping and assessment/review model
  with the supervisor — manual action required.
- `ARGUS-012`: Day 6 immutable train/validation/final-test protocol — done
  after deterministic role generation, independent manifest/audit
  reconciliation, repeat-hash verification, and focused failure tests.
- `ARGUS-013`: Day 7 executable leakage-test suite — done after 15 focused
  positive/failure tests, deterministic report regeneration, and independent
  report reconciliation. No waveform preprocessing or model training was
  performed.
- `ARGUS-014`: Day 8 deterministic waveform preprocessing — done after
  synthetic failure tests, deterministic real smoke regeneration, independent
  window-parent reconciliation, and full acceptance.
- `ARGUS-015`: Day 9 deterministic log-mel and audio feature representation —
  done after synthetic known-answer tests, lineage checks, deterministic real
  smoke regeneration and independent finite-value/parent reconciliation.
- `ARGUS-016`: Day 10 visual sanity inspection — done after guarded median-RMS
  selection, synthetic known-answer rendering, repeat-hash verification and
  human-visible review.
- `ARGUS-017`: Day 11 reusable evaluation metrics and threshold separation —
  done after synthetic known-answer tests, deterministic report regeneration,
  provenance rejection tests, and independent metric reconciliation.
- `ARGUS-018`: Day 12 handcrafted-feature One-Class SVM baseline —
  development implementation and pre-commit run done after 8 focused tests,
  guarded extraction of 14,700 feature windows, a nine-candidate search,
  deterministic rerun, and independent metric reconciliation. No final or
  target-adaptation recording was accessed.
- `ARGUS-019`: Day 13 baseline evaluation and reproducibility report — done
  after an isolated clean rerun at commit `b70546b`, exact score
  reproduction, independent metric reconciliation, section/error analysis and
  an honest weak-baseline conclusion. No protected role was accessed and the
  candidate grid was not expanded.
- `ARGUS-020`: Day 14 two-week reproducibility checkpoint — done after a
  clean-checkout full-data replay, exact baseline-score reproduction, 23
  tracked plus 2 local artifact checks, runtime-lock reconciliation and
  fail-closed scope tests. It is explicitly primary-workspace rather than
  independent non-author reproduction.
- `ARGUS-021`: Day 15 transparent statistical sanity baselines — done after a
  committed-builder rerun. The accepted evidence has
  prospective method declaration, hash-checked reuse of 14,700 approved
  development windows, training-normal reference fitting, calibration-normal
  threshold fitting, 480 recording scores, section metrics and comparison
  with the frozen OCSVM. The weak/inconsistent result is retained without
  post-hoc method selection or protected-role access.
- `ARGUS-022`: Day 16 all-feature shrinkage Mahalanobis baseline —
  done. The accepted committed-builder evidence contains 240 recording scores,
  training-only covariance hashes, section metrics and a frozen baseline
  comparison. No feature search, protected role, augmentation or raw audio was
  accessed; the weak low-FPR and section-dependent result remains explicit.
- `ARGUS-023`: Day 17 paired baseline uncertainty audit — done. The accepted
  committed-builder rerun reproduced all three CSV identities and all 18 paired
  candidate-minus-OCSVM intervals remained inconclusive. No winner or
  protected-data result is claimed.
- `ARGUS-024`: Day 18 normal-only autoencoder software gate — done. The
  accepted committed-builder rerun reproduced exact weights, losses and scores
  on the synthetic fixture; no dataset effectiveness or protected-role result
  is claimed.
- `ARGUS-025`: Day 19 frozen B3 source-development baseline — done. The
  committed-builder rerun accepted the unchanged model and its mixed
  source-development evidence (ROC-AUC 0.6186/0.5544 across the two roles),
  weak low-FPR recall and no superiority claim. Scores, metrics, comparison,
  model fingerprints, scope guards and final artifact identities are frozen.
- `ARGUS-026`: Day 20 frozen B3 failure analysis — accepted. All B3 identities
  reproduced; paired evidence is mostly inconclusive but identifies lower B3
  calibration ROC-AUC than B2, lower ranking pAUC than B1 and a strong
  section-02 residual failure. The committed-builder rerun retained every
  artifact identity without retraining choice, fault inference or protected-
  data access.
- `ARGUS-027`: Day 21 full 2D log-mel cache — accepted. The 14,700
  finite `198 x 64` tensors and their lineage reproduced across repeated full
  builds and the committed-builder rerun with exact Day 9/12 parity. No
  normalization, augmentation, training, scoring or protected-role access
  occurred.
- `ARGUS-028`: Day 22 compact CNN software gate — accepted. The frozen
  45,131-parameter B5 core,
  training-only per-mel normalization, section-identity objective,
  128-dimensional embedding and section-conditional covariance score pass the
  synthetic determinism checks from committed builder `0fe2af9`. No dataset
  cache or benchmark role was opened.
- `ARGUS-029`: Day 23 frozen B5 source-development baseline — accepted. The
  unchanged committed-builder replay reproduced the model, loss, references,
  all 240 scores and metric identities. Mixed ROC-AUC 0.6292/0.5611 and weak
  low-FPR recall remain frozen without tuning or protected-role access.
- `ARGUS-030`: Day 24 B5 uncertainty and failure audit — accepted. The
  unchanged committed-builder replay reproduced all six scientific artifact
  identities. All 18 pooled differences remain inconclusive, the two
  unadjusted non-zero section intervals point in opposite directions, and all
  107 B5 errors remain traceable without tuning or protected-role access.
- `ARGUS-031`: Day 25 deterministic additive-noise software gate — accepted.
  The unchanged committed-builder replay reproduced the measurement identity.
  Four synthetic candidate-SNR mixes achieve the requested RMS SNR within
  tolerance and exercise shared-gain clipping prevention. No environmental
  source, final H1 policy, model result or robustness claim is selected.
- `ARGUS-032`: Day 26 official environmental-noise source governance —
  accepted. The unchanged committed-builder replay selected all 17 current
  official 16 kHz archive objects and reproduced their exact metadata
  identities. Official count/licence discrepancies remain explicit; no audio
  was acquired, audited or admitted.
- `ARGUS-033`: Day 27 DEMAND archive acquisition and safe extraction —
  accepted. The unchanged committed-builder replay reproduced all 17 archive
  and 272 extracted-file identities. At the end of that gate the WAV files
  were unaudited and unadmitted; Day 28 subsequently audited them but did not
  admit them.
- `ARGUS-034`: Day 28 DEMAND WAV identity and property audit — accepted after
  unchanged committed-builder replay from `1ec22ec34d4adc2e3e2d9330127cf583ae627ea8`.
  The candidate CSV
  contains all 272 receipt-listed files; each matched size/CRC32/SHA-256 and
  decoded as 16 kHz mono PCM S16LE with a measured duration of 300.004 seconds.
  No exact file duplicates or extraction-tree extras were observed. The rows
  remain unassigned and unadmitted; endpoint flags do not prove clipping.
- `ARGUS-003`: the controlled noise-augmentation comparison remains active,
  now on MIMII DUE as the primary dataset under ADR-008. The DCASE 2020
  parser/loader remains a secondary tested implementation. No DUE-specific
  DEMAND adapter or real-data augmentation result exists yet.
- `ARGUS-035`: Day 29 prerequisite review — accepted after unchanged replay
  from `ad332ba63c4f1c6bd92ef94dde9286945d09d0e6`. The technical report keeps
  all 272 files unassigned and groups their channels by archive. That was the
  status at the time; the project owner later authorized controlled private
  use, while file groups and experiment roles remain to be selected.
- `ARGUS-036`: Day 30 synthetic SNR pipeline — accepted after unchanged
  committed-builder replay from `f93205922d94fc0f9e0c812dd67c008d601d962e`.
  Exact report/provenance hashes are in `docs/day30_review.md`. No MIMII
  audio/model or performance metric was used.
- `ARGUS-037`: Day 31 SNR-to-B5 integration — accepted after unchanged replay
  from committed builder `277681d`. The same 72 generated normal parents (24
  per synthetic section) feed the clean and augmented B5 runs, with frozen
  Day 9 features, B5 architecture, optimizer schedule and seed. The report
  and provenance hashes are recorded in `docs/day31_review.md`; no dataset
  data or benchmark metric is used.
- `ARGUS-038`: Day 32 locked environment bootstrap — accepted from the
  user's local verification: `pip check` clean, repository policy pass (338
  paths), and 259 tests pass. The full suite includes the exact Day 14 runtime
  lock check, including `joblib==1.5.3`.
- `ARGUS-039`: Day 33 frozen split lineage gate — accepted as a documentation
  and evidence audit. Recording-level IDs, paths and hashes are unique, but
  parent/session lineage remains unknown; the split README now states this
  limitation and no split or model experiment was changed.
- `ARGUS-040`: Day 34 controlled-noise experiment readiness audit — accepted
  as a historical no-go decision. It was superseded for a new dataset path by
  the project owner's later authorization; it remains accurate for the old
  MIMII DUE split and the time of that audit. No dataset/model run occurred.
- `ARGUS-041`: Per-machine DCASE 2020 MIMII + DEMAND data pipeline — done as a
  tested software pipeline. It strictly parses the official filename pattern,
  preserves train/test roles, builds hash-bearing machine manifests, and
  creates deterministic SNR-mixed PyTorch views from explicitly authorized,
  archive-selected DEMAND noise. Tests use generated WAV fixtures only; the
  local MIMII DUE tree is deliberately rejected and no scientific SNR settings
  or model results are claimed; see `docs/day35_review.md`.
- `ARGUS-042`: DUE-primary noise-augmentation path — active. ADR-008 keeps the
  existing MIMII DUE pump dataset and split v1 as primary, with DCASE 2020
  retained as secondary code only. The prospective plan defines source-only
  fitting, archive-disjoint DEMAND roles, clean validation, sealed target
  final evaluation, and the unknown-session-lineage limitation. A
  source-only DUE waveform adapter, pinned 10/7 archive roles, prospective
  three-seed experiment configuration, and fixture tests are implemented.
  Day 36 adds a feature-level bridge from DUE+DEMAND training views to the
  unchanged B5/log-mel trainer; real manifest/split/cache orchestration,
  paired-run driver, and frozen source-only evaluation are still pending. No
  real-data augmentation result exists; see `docs/day36_review.md`.
- December 3 update to `ARGUS-042`. The controlled B5 fit and fixed-panel
  descriptive evaluation are complete. The remaining noise ladder and
  separate source/target evaluation are active. See
  [paired B5 fit and evaluation](b5_paired_fit_runner.md).
- `ARGUS-044`: Day 41 common baseline and Gate 2 sequence — recorded. The
  clean source-development table reproduces from the committed builder.
  Habib reported supervisor approval for one source-only Model P ablation
  before the first target evaluation at Gate 6. See the
  [Day 41 review](day41_review.md) and
  [reported decision](audits/day41_baseline_and_target_sequence_v1/decision_record.json).
- `ARGUS-045`: Source-only Model P compactness ablation — active. The
  [protocol draft](model_p_compactness_source_v1.md) proposes one change to
  the clean B5 training objective. The generated integration reproduced
  the existing B5 control for all three seeds. The one-attempt launch scope
  is prepared for review. Acceptance of the recipe, advancement rule and
  exact real execution scope remains pending.

## Team ownership and execution contingency

The registered delivery model contains three student roles defined by the PSD.
Habib is the technical lead and current primary implementer until role
acceptance is confirmed, so open work does not silently stall. Principal final
results still require non-author reproduction or a documented
supervisor-approved alternative; neither is fabricated.
