# Per-machine MIMII + DEMAND data pipeline

## Dataset contract

This implementation targets the **DCASE 2020 Task 2 development release of
MIMII pump audio**, whose official layout is `dev_data/pump/{train,test}` and
whose WAV names encode condition, machine ID and recording index, for example
`normal_id_00_00000000.wav`. The official record describes single-channel,
approximately 10-second recordings at 16 kHz; `train` contains normal clips,
while `test` contains normal and anomalous clips. See the
[official Zenodo record](https://zenodo.org/records/3678171).

The official DCASE 2020 release says its MIMII clips already contain machine
sound **and environmental noise**. Therefore this project must call the
conditions **unaugmented MIMII** and **DEMAND-augmented MIMII**, not “clean” and
“noisy.” Adding DEMAND measures the effect of *additional* noise; the base
audio is not acoustically noise-free. The DCASE record lists the release under
CC BY-NC-SA 4.0. This repository records the source terms; it does not give
legal advice or authorize redistribution.

The dataset already extracted in this workspace is MIMII DUE, whose pump
files are section/domain named. It is intentionally **not** accepted by this
scanner. Download/extract the DCASE 2020 pump development archive separately
to `data/raw/mimii_dcase2020/dev_data/pump/`; preserve the existing MIMII DUE
files and frozen split.

## Per-machine and partition rules

- A dataset instance contains exactly one requested ID (`00`, `02`, `04`, or
  `06`). Build four separate loader pairs; never concatenate IDs into one
  training/evaluation loader.
- Keep the supplied `train` and `test` folders. Do not randomly split files
  or windows. Training rejects every non-normal item. Test can carry normal
  and anomalous labels for scoring only.
- Filename ID supports individual-machine grouping. It does not establish
  that clips within one ID come from independent sessions; no such stronger
  claim is made.
- Every source file is hash-indexed. Exact duplicate bytes across the indexed
  inventory fail closed. The portable CSV manifest is created once and is
  never silently overwritten.

## DEMAND selection and mixing

`load_demand_noise_pool` reads the existing Day 28 audit inventory and accepts
only explicitly listed archive SHA-256 groups. It rechecks file size, bytes,
PCM format and audit status. It requires a recorded project-owner
authorization reference but does not adjudicate a licence. Historical audit
rows remain unchanged. Train/evaluation noise banks must use **different
archive SHA-256 groups**; sibling channel files from one archive cannot be
split between the two banks. Digital-endpoint candidates fail closed, while
the existing near-full-scale review flag is retained in provenance.

For every noise-mixed view, the PyTorch Dataset returns both the original
`base_waveform` and a separately allocated `waveform`, plus parent/noise
hashes, archive group, requested and achieved SNR, SNR error, deterministic
noise segment bounds, and authorization reference. Train transforms are keyed
by seed, epoch, recording ID and view. Evaluation uses one explicit SNR per
Dataset instance and does not mutate or replace the original clip. Sample-rate
conversion is never implicit.

The caller must explicitly provide the SNR value(s), augmentation probability,
seed, and authorized DEMAND archive groups. No scientific SNR schedule or
probability is selected by this pipeline. Use `require_disjoint_demand_pools`
before creating both training and noisy-evaluation banks.

## Build the MIMII inventory

After manually placing the DCASE 2020 pump release in the path above, run:

```powershell
python scripts/build_mimii_machine_manifest.py
```

The script writes
`data/manifests/mimii_dcase2020_pump_machine_manifest_v1.csv` with relative
paths, labels, IDs, WAV header fields and SHA-256 values. It does not mix noise
or train a model. If the path is absent, the current MIMII DUE files are not a
substitute.

## PyTorch usage shape

For each machine ID, call `records_for_machine(...)`, then create separate
`MachineScopedMimiiDemandDataset` instances with the same selected training
records:

1. `mode="unaugmented_train"` for the control.
2. `mode="demand_augmented_train"` for the treatment, with explicitly chosen
   `snr_db_values`, `augmentation_probability`, `seed`, and a train-only
   DEMAND pool.
3. `mode="unaugmented_eval"` for the original test condition.
4. `mode="demand_noisy_eval"` separately for each predeclared SNR, with an
   archive-disjoint evaluation DEMAND pool.

The intended Python call pattern is:

```python
from pathlib import Path

from argus.audio.mimii_demand_dataset import (
    TRAIN_NOISE_ROLE,
    MachineScopedMimiiDemandDataset,
    load_demand_noise_pool,
    require_disjoint_demand_pools,
)
from argus.data.mimii_dcase2020 import records_for_machine, scan_dcase2020_pump

repo = Path.cwd()
records = scan_dcase2020_pump(
    repo / "data/raw/mimii_dcase2020/dev_data/pump"
)
train_noise = load_demand_noise_pool(
    repo,
    repo / "data/manifests/demand_noise_audio_audit_v1.csv",
    archive_sha256s=TRAIN_ARCHIVE_SHA256S,  # explicitly frozen in experiment config
    pool_role=TRAIN_NOISE_ROLE,
    authorization_reference="user-explicit-use-decision-2026-10-03",
)

for machine_id in ("00", "02", "04", "06"):
    machine_rows = records_for_machine(records, machine_id)
    train_rows = tuple(row for row in machine_rows if row.partition == "train")
    # Construct one unaugmented control and one treatment Dataset from train_rows.
    # Set SNRs, augmentation probability and seed from the frozen experiment TOML;
    # do not tune them on the official test partition.
    treatment = MachineScopedMimiiDemandDataset(
        train_rows,
        machine_id=machine_id,
        mode="demand_augmented_train",
        seed=EXPERIMENT_SEED,
        sample_rate_hz=16_000,
        noise_records=train_noise,
        snr_db_values=EXPERIMENT_SNR_DB_VALUES,
        augmentation_probability=EXPERIMENT_AUGMENTATION_PROBABILITY,
    )
```

`TRAIN_ARCHIVE_SHA256S`, `EXPERIMENT_SEED`, `EXPERIMENT_SNR_DB_VALUES`, and
`EXPERIMENT_AUGMENTATION_PROBABILITY` above are placeholders, not selected
values. If an evaluation DEMAND pool is created, load it with role
`augmentation_noise_eval_only` and call `require_disjoint_demand_pools` before
creating noisy evaluation datasets.

Only one machine ID may be passed to each Dataset. The sample returns a full
waveform. Use `collate_mimii_variable_length` with PyTorch's DataLoader to keep
clips as waveform lists rather than silently padding them; window duration,
downstream batching and the model's calibration protocol must be fixed in the
experiment configuration before training.
Because the official test set is the anomaly-scored partition, do not inspect
its metrics to choose SNRs, augmentation probability, architecture or
threshold. Freeze those choices before the first evaluation.

## Current execution status

Parser, manifest builder, and deterministic PyTorch mixing Dataset are
implemented and tested on generated WAV fixtures. No DCASE 2020 pump archive
is present in the repository, no real DEMAND waveform was mixed, and no
training/evaluation experiment or performance metric was run. The project
owner's 2026-10-03 instruction authorizes use of DEMAND for this pipeline; this
authorization does not change historical source-audit rows or grant
redistribution rights.
