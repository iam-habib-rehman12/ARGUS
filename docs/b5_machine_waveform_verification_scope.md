# B5 machine waveform verification scope

This is a proposed single verification batch for the machine parents admitted
by the closed v3 metadata grant. The [exact scope](../configs/evaluation/b5_machine_waveform_verification_v1.json)
binds all four artifacts, their SHA-256 digests, the cohort operations,
verification code and output destination. The digests come from the recorded
initial admission outcome. Scope preparation uses tracked source evidence
and generated fixtures.

## Decision requested

Approve one batch to open the four named v3 artifacts once each and verify
each admitted source machine WAV once. In order, read the outcome, audit,
machine declarations and noise declarations. Check each SHA-256 before
opening the next artifact. Verify both packages against the completed
outcome, then check every machine parent's role and path before opening
the first WAV. The approved parent list is exactly the machine package
anchored by its digest.

| Admitted machine cohort | Role guard used for each parent |
| --- | --- |
| Source training normals | `model_fitting` |
| Source calibration normals | `normal_only_threshold_fitting` |
| Source selection normals and anomalies | `model_comparison` |

The operation labels configure the existing role guard. The batch verifies
parent SHA-256, mono 16 kHz PCM16, 160,000 complete frames and five
nonoverlapping 32,000-sample bounds. It never decodes noise audio, reads
protected machine roles, extracts features, fits a model or threshold, or
calculates a score. The existing freeze requirement applies to reserved
evaluation-noise audio.

The batch reserves `outputs/b5_machine_waveform_verification_v1/` and writes a
durable debit before input opens. It opens each approved artifact or machine
parent at most once, checks its byte cap, and stops on the first failure.
The cap is 1 MiB per outcome or audit, 128 MiB per metadata package and 4 MiB
per machine WAV. A failure spends the reservation and publishes only
stage and counts when the destination allows it. A success atomically
publishes `result.json` with the verified parent identities, hashes and
sample bounds. The command returns counts and the result SHA-256 and writes
no waveform bytes or feature cache.

Real execution requires a recorded decision tied to the scope digest
and reviewed commit, a pinned approval seal and a clean original checkout.
The seal starts unset. Approval for this batch does not reopen the v3
administrative grant or cover training, noise audio or final evaluation.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/review_b5_machine_waveform_verification.py --require-committed
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_b5_waveform_verification.py
```
