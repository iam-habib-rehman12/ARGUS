# B5 paired fit and freeze

The runner fits the adopted clean and DEMAND-augmented arms for the three
fixed seeds and 12 epochs. Both arms use the same training normals, clean
normalizer, initialization and shuffle. The treatment uses the pinned legacy
probability, parent, crop and SNR draws. Every applied crop records its noise
parent, archive, byte hash, role and sample bounds. Each encoder fits its own
section references on the same clean training windows and calibrates its own
threshold on clean source calibration normals.

The [runner](../src/argus/models/matched_reference_fit_runner.py) takes an
admitted catalog and caller-authorized buffer readers. It validates the full
declared panel and rejects overlapping roles, IDs, bytes or known machine
lineages before invoking either reader. It requests buffers for training
normals, calibration normals and training noise. It checks each WAV against
its admitted parent and verifies sample bounds before feature extraction.
Selection and reserved noise participate only through their declarations.

One exclusive destination holds the debit, three augmentation lineage files
and six NumPy state bundles. An atomic publication makes `freeze.json`
available after all six encoder, reference and threshold states have been
written. The verifier requires the expected freeze hash and run binding,
checks the complete seed/arm grid and file digests, and reconstructs and
checks every state. An incomplete batch cannot publish a freeze. State bundles
and records belong in ignored runtime outputs.

The [fit launcher](../scripts/launch_b5_paired_fit.py) prints the proposed scope
from source. It binds the producing source and locked environment, the two
closed lineage receipts and the exact four admitted artifacts. The scope
allows one fit attempt, with at most one open each for 2,700 training normals,
60 calibration normals and 160 training-noise parents. Selection and reserved
audio have zero opens in this stage. The launcher spends its attempt before
opening an admitted artifact and writes its receipt under
`outputs/b5_paired_fit_launch_v1/` after restoring and verifying all six states.

Running the launcher with `--execute` requires a clean producing commit
with explicit approval at `docs/audits/b5_paired_fit_launch_v1/approval.json`.
The approval records `scope_id`, `scope_sha256`, `reviewed_commit`,
`approved_by`, `decision_date` and `exact_decision`. The reviewed commit must
contain the source and environment bindings used by the launch.

The [frozen selection scorer](../src/argus/models/matched_reference_frozen_selection.py)
requires the exact freeze digest, catalog and log-mel binding before invoking
caller-authorized selection and reserved-noise readers. It uses the legacy
seed and condition key to draw one mixture per parent for both arms within a
seed. It reports the full 90-cell descriptive grid and retains crop lineage.
The December 3 fit receipt records six verified states and binds the fit
to `5d3deff`. The freeze SHA-256 is
`d71c7efcc93166632dee7dd62b95e7798fcbb6817ebd3c6847aa130aca28a1e0`.

## Reserved evaluation

The [evaluation launcher](../scripts/launch_b5_paired_evaluation.py) derives
the proposed scope from source and the pinned fit receipt and freeze hashes.
Review it from a clean checkout with `--require-committed`. The scope covers
one evaluation attempt, one open per admitted artifact, one open for each of
120 source selection recordings and one open per eligible reserved noise
parent drawn by the pinned keys, up to 112 across the seven reserved archives.
It assigns zero training, calibration or protected audio opens.

Execution requires explicit approval for that scope digest under
`docs/audits/b5_paired_evaluation_v1/approval.json`. The launcher verifies the
fit receipt and restores all six states before the scorer can open any audio.
An exclusive attempt record precedes reading the four admitted packages.
The completed report records 90 metric cells, 45 treatment-minus-control
comparisons and 3,600 recording scores with linked crop provenance. Results are
descriptive for the fixed source-development panel. The report and receipt are
published under `outputs/b5_paired_evaluation_v1/`.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/launch_b5_paired_fit.py
.\.venv-recovery\Scripts\python.exe -B scripts/launch_b5_paired_evaluation.py --require-committed
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/models/test_matched_reference_fit_runner.py
```
