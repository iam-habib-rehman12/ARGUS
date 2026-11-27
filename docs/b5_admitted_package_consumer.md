# B5 admitted packages and machine waveform verification

The [closed v3 admission](audits/b5_input_admission_v3_2026_11_27/closure.json)
is the trust anchor for the package consumer. The source-only inspector binds
the closure, archive assignment and producer path contract. The consumer
takes the exact outcome, audit and two package byte buffers from a caller
authorized to load them. It checks the outcome and every SHA-256 before
passing out immutable parent declarations. Machine declarations retain their
original producer path and separately mapped repository path. The development
role guard checks each machine parent against its requested operation.

The machine verifier takes a separately supplied WAV buffer, checks its
parent SHA-256 and requires mono 16 kHz PCM16 with 160,000 complete frames.
It returns the parent identity and the five ordered, nonoverlapping
32,000-sample bounds. Bounds carry their original recording identity through
the returned parent. No feature or cache writes occur in either component.
Verification so far uses generated packages and WAV buffers.

The next review should bind the four admitted artifact paths and exact hashes
to a scoped loader. Specify the machine cohort roles and the audio I/O for
each stage. Keep the existing training and reserved evaluation noise
assignment, with reserved evaluation-noise audio held until the batch is
frozen. The administrative grant remains closed and protected machine
partitions stay sealed. The prospective B5 run still needs noise-buffer
verification, paired mixture binding and a frozen run configuration.

```powershell
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_matched_reference_admitted_packages.py tests/governance/test_matched_reference_machine_paths_v3.py
```
