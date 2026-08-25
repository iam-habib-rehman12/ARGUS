# Day 26 review: environmental-noise source governance

## Outcome

Day 26 selected DEMAND version 1.0 for a future governed acquisition. The
selection is prospective and non-cherry-picked: all 17 current official Zenodo
API objects matching `_16k.zip`, totaling `1,767,129,401` compressed bytes.
Each name, content URL, published size and MD5 is frozen in configuration.

## Evidence

- `configs/data/demand_noise_source_v1.toml`
- `docs/noise_source_governance_protocol.md`
- `docs/noise_source_registry.md`
- `THIRD_PARTY_DATA.md`
- `src/argus/data/noise_source.py`
- `scripts/verify_noise_source.py`
- `tests/data/test_noise_source.py`
- `data/manifests/demand_noise_source_verification_v1.json`

The canonical verified official-metadata identity is
`0cb4bccfeeea9596dd22f66a87e2a170670e7e2468fa36878b5bd20c073d4b43`.
The final accepted verification-report SHA-256 is
`42b99cc1529cbcf5b3b96b13a1cd4039b76dbb8379168ffd3592261ed3f3f3e8`.

## Retained discrepancies

The official prose says 15 recordings while the current API exposes 17
matching 16 kHz archive objects. The prose states CC BY-SA 3.0 while the API
licence field is `cc-by-4.0`. Both facts remain visible; Argus uses CC BY-SA
3.0 only as a conservative project compliance basis and does not authorize
redistribution or claim legal resolution.

## Scope and conclusion

No DEMAND documentation or audio was downloaded, extracted or decoded. Actual
sample properties, local SHA-256 values, channel choice and file-level noise
manifest remain unknown. No pump audio was augmented; no model, threshold,
benchmark metric, target/final data or robustness claim entered this gate.

Day 26 is accepted after the unchanged replay from committed builder
`24215949b10ebcb63ab8b327ecf287349bb02ff7`. All builder identities matched,
no unexpected dirty path entered the run and the unrelated `LICENSE` change
remained excluded. A separate DEMAND acquisition and audio-audit gate may now
begin; real augmentation is still prohibited.
