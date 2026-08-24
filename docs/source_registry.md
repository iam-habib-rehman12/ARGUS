# Dataset and source registry

## Registry status

- Initial verification date: 2026-08-17 (Asia/Karachi)
- Verified by: Codex against the official Zenodo and DCASE pages
- Codex source/provenance audit: **completed for the registered metadata on Day 2**
- Required supervisor review: **pending before model-development decisions that depend on dataset interpretation**
- Local archive acquired: **yes — Day 3**
- Local checksum verified: **yes — published MD5 and local SHA-256 recorded**
- Per-file manifest: **yes — 4,209 rows on Day 4**
- Decoded-audio audit: **yes — 4,209 verified/readable rows on Day 5**
- Recording-level roles: **yes — 4,209 exclusive assignments frozen on Day 6**

## MIMII DUE pump development archive

| Field | Recorded value |
|---|---|
| Dataset | MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions |
| Official record | https://zenodo.org/records/4740355 |
| DOI | `10.5281/zenodo.4740355` |
| Zenodo record ID | `4740355` |
| DCASE release label | Development dataset version 1.0 |
| Initial machine type | Pump |
| Archive name | `dev_data_pump.zip` |
| Published exact size | `1,077,021,452` bytes (`1.1 GB` display value) |
| Checksum algorithm | MD5 |
| Expected archive checksum | `8c7090f0974336404070315a1e1445f4` |
| Published dataset licence | CC BY-NC-SA 4.0 |
| Licence URL | https://creativecommons.org/licenses/by-nc-sa/4.0/ |
| Access date | 2026-08-17 |
| Verification status | Official metadata and local Day 3 archive verified |

## Reproducible acquisition endpoint

The primary MIMII DUE record and the official DCASE 2021 Task 2 development
record `https://zenodo.org/records/4562016` both publish
`dev_data_pump.zip` with exact size `1,077,021,452` bytes and MD5
`8c7090f0974336404070315a1e1445f4`. Day 3 uses the DCASE record's official API
content endpoint because it was more reliable on the acquisition host:

```text
https://zenodo.org/api/records/4562016/files/dev_data_pump.zip/content
```

The downloader must fail closed if the checksum does not match. A successful HTTP response alone is not acceptance.

## Published properties relevant to the initial audit

The official MIMII DUE record describes five industrial machine types and two domains, source and target. The DCASE 2021 task page describes the task recordings as single-channel, ten-second audio and defines development sections 00, 01, and 02.

The DCASE page describes the pump development-section shifts as:

- Section 00: submersible pump; viscosity variation between domains.
- Section 01: SNR variation between domains.
- Section 02: multiple pumps running simultaneously in the target domain; an anomalous condition may concern one or more pumps.

These are published descriptions, not substitutes for inspecting the downloaded archive.

## Day 4 local filename/path observations

- `4,209` supplied files have one manifest row and per-file SHA-256.
- Registered development sections `00`, `01`, and `02` all appear.
- Official filename fields contain source/target, train/test, and
  normal/anomaly values consistent with their supplied directories.
- The manifest represents `1,347,065,196` raw file bytes.

These observations do not prove audio readability or physical-machine
independence.

## Day 5 local decoded-audio observations

- All 4,209 manifested files retained their expected size and SHA-256 and
  decoded successfully.
- All 4,209 were observed as 16 kHz, mono, PCM S16LE WAV files with 160,000
  frames and a 10-second duration.
- All 4,209 observed file SHA-256 values were distinct; this proves only that
  no exact byte-duplicate pair was observed.
- The reviewed candidate rules found no digital endpoint hits, near-full-scale
  candidates, or silent candidates. These are measured indicators, not a
  general guarantee that every waveform is artifact-free.

## Explicitly unknown after the Day 5/6 gates

- Re-encoded, excerpted, or acoustically near-duplicate recordings
- Whether a recoverable parent-recording identifier exists
- Whether section boundaries provide independent physical pump identities
- Any filename token not defined by an official source

Unknown values must remain null or `unknown`; they must not be inferred from convenience. The Day 6 role allocation preserves these limitations rather than claiming that record-level separation proves session independence.

## Primary references

1. Official dataset record: https://zenodo.org/records/4740355
2. Official DCASE development record: https://zenodo.org/records/4562016
3. Official DCASE 2021 Task 2 description: https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds
4. Dataset paper: R. Tanabe et al., “MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions,” arXiv:2105.02702, 2021. https://arxiv.org/abs/2105.02702
5. Official DCASE 2021 autoencoder baseline repository: https://github.com/y-kawagu/dcase2021_task2_baseline_ae

## Software reference used for Day 18

- Official scikit-learn 1.9 `MLPRegressor` API: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html

The API documents multi-output regression targets, fixed integer
`random_state`, Adam, epoch semantics for `max_iter`, early-stopping behaviour,
loss curves, weights and biases. This supports the implementation interface;
it is not evidence about acoustic anomaly-detection effectiveness.

## Citation reminder

Before publishing the thesis or repository, copy the official citation exactly from the dataset record or paper and review the final bibliography with the supervisor.
