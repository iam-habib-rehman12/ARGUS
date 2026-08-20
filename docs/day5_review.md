# Day 5 decoded-audio audit review

- Date: 2026-08-20
- Owner and primary implementer: Habib
- Source authority: frozen Day 4 manifest
- Experimental split created: no
- Preprocessing or normalization performed: no
- Model training performed: no

## Objective

Determine whether every manifested pump WAV remains byte-identical and
readable, measure its decoded technical and full-recording level properties,
and identify exact byte-duplicate groups before split design.

## Question → experiment → evidence → conclusion

**Question:** Can every Day 4 manifest row be located, independently rehashed
and decoded without silently excluding failures or altering the raw audio?

**Experiment:** In deterministic manifest order, locate each raw file,
recompute its size and SHA-256, decode the complete PCM WAV, measure header,
duration, peak and RMS indicators, group equal observed SHA-256 values, save
one audit row per manifest row, then repeat the complete audit.

**Evidence:** Both complete runs produced canonical audit CSV SHA-256
`49d22cd93c68444acb2dd16edb5d23bebfc0a1b326be3a2604225af0c90ee5f8`.
Independent CSV-to-manifest reconciliation found 4,209 unique `file_id` values,
zero missing joins, zero expected/observed hash differences and zero non-OK
rows.

**Conclusion:** The extracted MIMII DUE pump data has passed the Day 5 decoded-
audio integrity gate. It is ready for recording-level split-protocol design,
not for model training. The audit establishes local file properties; it does
not establish physical recording lineage or diagnose faults.

## Observed decoded properties

These are measurements from the verified local extraction, not guessed dataset
properties.

| Property | Observation |
|---|---:|
| Manifest/audit rows | 4,209 |
| Size and SHA-256 verified | 4,209 |
| Successfully decoded | 4,209 |
| Missing, altered or unreadable | 0 |
| Sample rate | 16,000 Hz on 4,209 files |
| Channels | Mono on 4,209 files |
| Subtype | 16-bit signed little-endian PCM on 4,209 files |
| Frames | 160,000 on 4,209 files |
| Duration | 10.0 seconds on 4,209 files |
| Total decoded samples/frames | 673,440,000 mono frames |
| Total decoded audio bytes | 1,346,880,000 |
| Distinct observed SHA-256 values | 4,209 |
| Exact byte-duplicate groups | 0 |

## Amplitude screening

Levels are fractions of signed 16-bit full-scale magnitude over complete
recordings and all channels.

| Indicator | Observation |
|---|---:|
| Peak fraction minimum | 0.054840088 |
| Peak fraction maximum | 0.429687500 |
| Peak fraction mean | 0.083440620 |
| RMS fraction minimum | 0.014160156 |
| RMS fraction maximum | 0.040191650 |
| RMS fraction mean | 0.017721041 |
| Digital endpoint hits | 0 |
| At/above 99.9% full-scale candidates | 0 |
| All-zero silent candidates | 0 |

No endpoint or near-full-scale candidate was observed under the documented
screen. This is not proof that the original acquisition chain never clipped;
it means the decoded files do not reach the configured digital thresholds.

## Integrity and leakage implications

- Exact byte duplication is not a current split-grouping problem because no
  duplicate group was observed.
- `parent_recording_lineage` remains `unknown` for all 4,209 rows. Equal absence
  of byte duplicates does not prove that files came from independent sessions.
- Sections and filename indices are not promoted to physical-machine or parent-
  recording identities without evidence.
- Day 6 must assign roles at the complete-recording level before any fixed-
  duration windowing. Windows from one file can never cross data roles.
- Final-test recordings remain prohibited from normalization fitting,
  augmentation sourcing, hyperparameter selection and threshold fitting.

## Automated and independent checks

| Check | Result |
|---|---|
| Focused positive/failure-path tests | 6 passed |
| Full repository test suite | 60 passed |
| Repository policy | PASS; 102 tracked/untracked candidate paths checked |
| Complete manifest coverage | 4,209 / 4,209 |
| Manifest-to-audit identity/hash join | 0 failures |
| Recomputed raw size/SHA-256 | 4,209 verified |
| Decoder status | 4,209 OK |
| Exact duplicate rows | 0 |
| Unknown lineage retained | 4,209 rows |
| Deterministic full rerun | Identical audit CSV SHA-256 |
| Raw files modified | No |
| Split/preprocessing/model fields enabled | No |

## Versioned artifacts

| Artifact | Purpose |
|---|---|
| `configs/data/mimii_due_pump_audio_audit.toml` | Source, integrity, measurement and scope controls |
| `src/argus/data/audio_audit.py` | Deterministic integrity, PCM measurement and duplicate logic |
| `scripts/audit_audio.py` | Reproducible command-line entry point |
| `tests/data/test_audio_audit.py` | Positive, determinism and deliberate-failure tests |
| `data/manifests/mimii_due_pump_audio_audit_v1.csv` | One canonical decoded-audit row per Day 4 file |
| `data/manifests/mimii_due_pump_audio_audit_v1.meta.json` | Provenance, distributions, scope guards and conclusions |
| `docs/audio_audit_protocol.md` | Definitions, failure behavior and acceptance contract |

## Exit decision

Day 5 passes after the complete repository suite and policy checker confirm the
artifacts. The next technical task is Day 6 split-protocol design. Do not begin
windowing, feature extraction or model training first.
