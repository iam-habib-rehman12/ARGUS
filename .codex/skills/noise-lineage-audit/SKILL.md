---
name: noise-lineage-audit
description: Procedure for auditing parent-safe lineage and isolation in environmental noise splits.
---

# Noise Admission & Parent-Safe Lineage Audit Procedure

## Purpose
Ensure environmental noise recordings admitted into Argus for data augmentation or stress evaluation preserve strict parent-recording / session isolation, preventing room coloration and adjacent-window acoustic leakage across train and evaluation splits.

## Invariants
1. **Parent-Safe Isolation Before Windowing**:
   - Long ambient recordings (e.g. factory noise, DEMAND archives) must be split into disjoint sets at the **parent recording / session level** before any framing or windowing.
   - Sliced windows from a parent noise file must inherit exclusively that parent's assigned role (`augmentation_noise_train_only` or `augmentation_noise_eval_only`).
2. **Zero Split Overlap**:
   - The set intersection of parent recording IDs, archive IDs, and file SHA-256 digests between training augmentation and evaluation stress must be strictly empty.
3. **Lineage Preservation**:
   - Every noise window must record its parent file ID, parent file SHA-256 hash, archive group ID, sample boundaries, and inherited role.

## Execution Steps
1. Parse noise split configuration and load candidate noise manifest rows.
2. Verify provenance, legal clearance, and exact SHA-256 byte hashes for all candidate noise files.
3. Check partition boundaries: assert `set(train_parents).intersection(set(eval_parents)) == set()`.
4. Validate that windowing procedures do not mix windows across splits.
5. Record lineage audit receipt before authorizing any noise-augmented model training.
