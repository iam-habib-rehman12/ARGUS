# Dataset and source registry

## Registry status

- Initial verification date: 2026-08-17 (Asia/Karachi)
- Verified by: Codex against the official Zenodo and DCASE pages
- Codex source/provenance audit: **completed for the registered metadata on Day 2**
- Required supervisor review: **pending before model-development decisions that depend on dataset interpretation**
- Local archive acquired: **no — scheduled for Day 3**
- Local checksum verified: **no — cannot occur before acquisition**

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
| Published display size | `1.1 GB` — exact byte size not yet recorded |
| Checksum algorithm | MD5 |
| Expected archive checksum | `8c7090f0974336404070315a1e1445f4` |
| Published dataset licence | CC BY-NC-SA 4.0 |
| Licence URL | https://creativecommons.org/licenses/by-nc-sa/4.0/ |
| Access date | 2026-08-17 |
| Verification status | Official metadata verified; local archive verification pending |

## Reproducible acquisition endpoint

The Day 3 downloader should use the official record and verify the expected checksum. Candidate direct endpoint:

```text
https://zenodo.org/records/4740355/files/dev_data_pump.zip?download=1
```

The downloader must fail closed if the checksum does not match. A successful HTTP response alone is not acceptance.

## Published properties relevant to the initial audit

The official MIMII DUE record describes five industrial machine types and two domains, source and target. The DCASE 2021 task page describes the task recordings as single-channel, ten-second audio and defines development sections 00, 01, and 02.

The DCASE page describes the pump development-section shifts as:

- Section 00: submersible pump; viscosity variation between domains.
- Section 01: SNR variation between domains.
- Section 02: multiple pumps running simultaneously in the target domain; an anomalous condition may concern one or more pumps.

These are published descriptions, not substitutes for inspecting the downloaded archive.

## Explicitly unknown until local audit

- Exact archive byte size
- Exact extracted file count
- Sample-rate distribution
- Audio encoding/subtype and bit depth
- Whether every file is exactly ten seconds after decoding
- Whether every file is readable
- Duplicate and near-duplicate recordings
- Clipping and amplitude distributions
- Whether a recoverable parent-recording identifier exists
- Whether section boundaries provide independent physical pump identities
- Any filename token not defined by an official source

Unknown values must remain null or `unknown`; they must not be inferred from convenience.

## Primary references

1. Official dataset record: https://zenodo.org/records/4740355
2. Official DCASE 2021 Task 2 description: https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds
3. Dataset paper: R. Tanabe et al., “MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions,” arXiv:2105.02702, 2021. https://arxiv.org/abs/2105.02702
4. Official DCASE 2021 autoencoder baseline repository: https://github.com/y-kawagu/dcase2021_task2_baseline_ae

## Citation reminder

Before publishing the thesis or repository, copy the official citation exactly from the dataset record or paper and review the final bibliography with the supervisor.
