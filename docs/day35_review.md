# Day 35 review — per-machine MIMII + DEMAND input pipeline

> **Current priority update (2026-10-04):** this was a DCASE 2020 software
> implementation, not the primary research dataset. The PSD-aligned active
> dataset is MIMII DUE pump; retain this implementation as a tested secondary
> path and do not acquire DCASE 2020 data for the current experiment. See
> `docs/decisions/ADR-008-mimii-due-primary.md`.

- Date: 2026-10-03 (Asia/Karachi)
- Question: can we build a strict per-machine audio loader and deterministic
  DEMAND SNR-mixing layer without changing the old MIMII DUE split?
- Outcome: implementation and fixture tests accepted; real-data experiment not
  run.

## What changed

- Added a fail-closed parser/scanner for the DCASE 2020 MIMII pump folder and
  filename contract. It preserves the supplied `train`/`test` roles, requires
  normal-only training, checks IDs and exact file hashes, and writes a
  non-overwriting portable manifest.
- Added a per-machine PyTorch Dataset with separate unaugmented and
  DEMAND-augmented modes. SNRs, train probability, seed and machine ID are
  explicit parameters. Mixing is deterministic by seed/epoch/record/view and
  returns separate base and mixture tensors with provenance.
- Added an audit-manifest-backed DEMAND pool loader. It requires explicit
  archive SHA-256 groups plus a recorded project-owner authorization
  reference. Separate train and evaluation pools must be archive-disjoint.
- Documented that DCASE 2020 MIMII clips already contain environmental noise;
  report “unaugmented” versus “DEMAND-augmented,” not noise-free “clean” versus
  noisy.

## Verification

- DCASE filename/manifest tests: 6 passed.
- PyTorch DEMAND mixing/role tests: 6 passed.
- Repository smoke tests: 34 passed.
- Script help/import, JSON validation, repository policy check (347 candidate
  paths), and `git diff --check`: passed.
- All waveform tests used generated temporary WAV fixtures. No MIMII DCASE
  pump archive is present locally, no actual DEMAND file was mixed, and no
  model or performance metric was produced.

## Remaining before a real experiment

1. Place the official DCASE 2020 pump development release under
   `data/raw/mimii_dcase2020/dev_data/pump/`; the current local audio is MIMII
   DUE and is deliberately rejected by this scanner.
2. Run `python scripts/build_mimii_machine_manifest.py` and review the per-ID
   counts and hash-bearing manifest.
3. Freeze the per-ID experiment config, SNR levels, augmentation probability,
   seeds and evaluation threshold policy before scoring test data.
4. Choose explicit, archive-disjoint DEMAND SHA-256 allowlists for training
   and noisy evaluation.

No old MIMII DUE receipt, split, baseline artifact or DEMAND audit row was
rewritten. The owner's instruction supersedes the earlier DEMAND use-stop for
this new pipeline only; redistribution is not authorized by this code.
