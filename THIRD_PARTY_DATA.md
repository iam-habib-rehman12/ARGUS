# Third-party data

## MIMII DUE

- Full name: MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions
- Official record: https://zenodo.org/records/4740355
- DOI: https://doi.org/10.5281/zenodo.4740355
- Creator: Hitachi, Ltd. and the authors named by the official record
- Published dataset licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
- Licence URL: https://creativecommons.org/licenses/by-nc-sa/4.0/
- Initial candidate archive: `dev_data_pump.zip`
- Official acquisition record: https://zenodo.org/records/4562016 (DCASE
  2021 Challenge Task 2 Development Dataset)

The primary MIMII DUE record and the official DCASE development record both
publish `dev_data_pump.zip` with exact size `1,077,021,452` bytes and MD5
`8c7090f0974336404070315a1e1445f4`. The project retains the MIMII DUE record
as dataset provenance and uses the DCASE record as the Day 3 transfer source.

The dataset is not included in this repository. Anyone acquiring or using it is responsible for complying with the official dataset terms. The project-code notice in `LICENSE` does not replace or modify the dataset licence.

This file records provenance and is not legal advice. Any redistribution of original or adapted dataset material requires a separate licence review.

## DEMAND environmental-noise candidate

- Full name: DEMAND: a collection of multi-channel recordings of acoustic
  noise in diverse environments
- Official record: https://zenodo.org/records/1227121
- DOI: https://doi.org/10.5281/zenodo.1227121
- Version/date: 1.0; 2013-06-09
- Creators: Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent
- Prospective selection: all 17 current official API objects matching
  `_16k.zip`, totaling `1,767,129,401` compressed bytes
- Identity authority: official per-object size and MD5 values frozen in
  `configs/data/demand_noise_source_v1.toml`

The official record is internally inconsistent about licensing: its prose
states CC BY-SA 3.0 while its current API metadata field reports `cc-by-4.0`.
Argus preserves both statements and follows CC BY-SA 3.0 as the conservative
project compliance basis. This does not resolve the legal inconsistency or
authorize redistribution.

Day 27 acquired all selected archives through their frozen official URLs. All
17 published MD5 values, 17 local archive SHA-256 values, ZIP CRC/path
inventories and 272 extracted-file CRC/SHA identities passed. The aggregate
extracted-tree SHA-256 is
`0d1413ecd7da94aeee8c70a7bc9c2689a66fe23317d20342814e5481dfa6af5b`.

Actual audio properties, channel policy and admitted file manifest remain
unknown until the separate waveform audit. The acquisition result does not
authorize redistribution or use of DEMAND audio in augmentation.
