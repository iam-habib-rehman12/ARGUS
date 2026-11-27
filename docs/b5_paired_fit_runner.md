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

Generated tests run all six fits with the existing trainer and check the
published freeze, tampering, missing states, incorrect run bindings and
protected roles. The full-panel runtime and memory footprint remain
unmeasured. The source-only review checks the paired plan and the two closed
lineage receipts without opening the runtime outputs.

The next launch scope must bind the approved readers, exact input artifacts,
real-fit budget and destination. Reserved evaluation audio requires a
separately authorized stage and the verified real freeze.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/review_b5_paired_fit.py --require-committed
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/models/test_matched_reference_fit_runner.py
```
