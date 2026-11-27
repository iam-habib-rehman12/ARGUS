# B5 training-noise verification and paired comparison plan

The [exact request](../configs/evaluation/b5_training_noise_verification_v1.json)
binds the closed machine waveform verification, the four admitted artifacts,
the DEMAND archive assignment and the adopted comparison recipe. The machine
verification already covered the complete source development panel. Its
waveform files and private lineage table are outside this verification batch.

## Training-noise verification

The proposed batch opens each of the four admitted artifacts once. It checks
the declared noise parent IDs, archive SHA-256 digests and file SHA-256 digests
for zero overlap between training and reserved groups. It then opens each
eligible training parent once under the pinned DEMAND extraction root and
verifies its byte count, SHA-256, mono 16 kHz PCM16 frames and ability to
supply a complete 160,000-frame crop. It retains the parent ID, hash, archive,
role and validated sample extent in a hash-pinned private receipt. An
exclusive debit precedes all reads. Any mismatch spends the attempt and stops
the batch. No waveform samples or features are written.

This is a technical lineage check under the existing private-use record.
Archive-level isolation leaves physical environment and session dependence
unverified. Training-noise verification uses reserved metadata to check
declared isolation. The reserved waveform allowance is zero.

## Pinned comparison plan

Run clean and DEMAND-augmented training with the same source normal parents,
preprocessing and matched initialization for three seeds and 12 fixed epochs.
Use the legacy 0.5 training mix probability and four SNRs. Sort noise candidates
by repository-relative path to preserve the audit producer's ordering. For
training, draw probability, noise parent, crop and SNR in the legacy keyed
order. For each noisy evaluation condition and machine parent, use the
legacy seed and condition-index key. Both arms receive that same crop
within a seed. Seeds have separate keys.

The recipe uses each encoder's own clean training references, source-normal
calibration and fixed mean aggregation without score standardization. Report
the complete per-seed, arm, condition and section grid for ROC-AUC and
standardized pAUC at maximum FPR 0.1, the paired deltas and observed FPR.
Interpret the results descriptively for the fixed development panel.

The recipe and crop policy are pinned for review. A real comparison still
needs a verified runner, a scoped launch decision and an immutable freeze
receipt binding all six trained encoder, reference and threshold states.
Reserved evaluation audio remains sealed until that receipt exists and the
reserved evaluation stage is authorized. The training-noise verification
request carries zero comparison runs.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/review_b5_training_noise_verification.py --require-committed
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_b5_training_noise_verification.py
```
