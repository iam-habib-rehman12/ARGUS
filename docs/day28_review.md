# Day 28 review: DEMAND waveform audit

## Outcome

The accepted Day 27 receipt was the only inventory authority. The audit
rechecked every listed extracted file against its expected size, CRC32 and
SHA-256 before attempting a read-only PCM WAV decode. All 272 expected files
matched; no missing, unlisted, symlinked or special files were found in the
extraction tree.

All 272 files decoded as signed 16-bit little-endian PCM WAV, measured at
16,000 Hz and one channel per file. Each had 4,800,064 frames and duration
300.004 seconds. No exact complete-file SHA-256 duplicate groups were
observed. This does not establish independent recording-session lineage.

Peak fractions ranged from `0.012512207` to `1.000000000` full scale; RMS
fractions ranged from `0.001342773` to `0.106781006`. Four files hit a digital
endpoint and nine met the configured near-full-scale review flag. These are
measurement flags, not proof of physical clipping. No file was silent.

The candidate inventory remains **unassigned and unadmitted**. No channel was
selected, mixed, resampled or normalized. The audit did not access pump data,
assign a training role, augment audio, train a model, fit a threshold, compute
MIMII metrics, access a protected role, or make a robustness/domain-
generalisation claim. Archive names do not establish the actual acoustic
environment; semantic suitability, microphone identity, session lineage,
cross-dataset evaluation overlap and the official licence discrepancy remain
unresolved.

## Evidence

- `configs/data/demand_noise_audio_audit_v1.toml`
- `docs/noise_audio_audit_protocol.md`
- `src/argus/data/demand_noise_audio_audit.py`
- `scripts/audit_demand_noise_audio.py`
- `tests/data/test_demand_noise_audio_audit.py`
- `data/manifests/demand_noise_audio_audit_v1.csv`
- `data/manifests/demand_noise_audio_audit_v1.meta.json`
- `docs/noise_source_registry.md`

Candidate CSV SHA-256:
`38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034`.
Metadata receipt SHA-256:
`3b2a5fa08c7a54592ce5deda886da59078609141432a7ddeeab9e0bd6d8d8aab`.

The audit was run twice before commit and reproduced identical candidate CSV
and metadata receipt bytes. The unchanged builder was then replayed from
commit `1ec22ec34d4adc2e3e2d9330127cf583ae627ea8`; the receipt records
`accepted_committed_builder_rerun`, with no unexpected dirty paths. The only
preserved dirty path was the unrelated, pre-existing `LICENSE` edit. Final
metadata receipt SHA-256:
`dc1741e00a8b95be36b840a7dcde69d603f7b1902d18dd3ba3cd1d88efbe3008`.

Day 28 is accepted as an identity/readability audit only. It does not admit
noise or authorize augmentation.

## Next gate

Under a separate protocol, decide whether and how any candidate files may be admitted for
training-only noise augmentation. Do not choose channels or SNRs from model
results, and do not start a robustness experiment until source-use, file-role
and isolation rules are explicit.
