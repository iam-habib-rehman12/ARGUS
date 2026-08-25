# Day 26 environmental-noise source governance protocol

## Question

Can one real environmental-noise source be selected from official evidence
without downloading audio, guessing licence terms or cherry-picking files?

## Selection rule

The selected source is DEMAND version 1.0 at Zenodo record `1227121`. The
future acquisition scope is every current official API file key matching
`_16k.zip`. This produces 17 archive objects totaling `1,767,129,401` bytes.
Selecting all matching objects avoids choosing environments after observing
model results. The 48 kHz objects and the one current 48-kHz-only `SCAFE`
object are outside this exact rule.

An archive filename is only an official object identity. Its acoustic content,
duration, sample format, channel usability and semantic environment remain
unknown until the archive is acquired and audited.

## Official-evidence discrepancies

The official record prose says that version 1.0 provides 15 recordings, while
the current official API exposes 17 `_16k.zip` objects. These numbers describe
different official views and are retained without inventing a reconciliation.

The record prose explicitly applies CC BY-SA 3.0 to the work, audio and
documentation, while the current API licence metadata field is `cc-by-4.0`.
Argus records both. For project compliance it follows the more restrictive
CC BY-SA 3.0 attribution/share-alike basis; repository redistribution of DEMAND
audio remains prohibited pending a final licence review. This is a project
governance rule, not legal advice.

## Verification

The verifier queries `https://zenodo.org/api/records/1227121` and fails unless:

- record ID, DOI, concept DOI, title, version, date and creators match;
- the official description retains its channel/rate and licence statements;
- API file count and total bytes match the reviewed snapshot;
- `DEMAND.pdf` matches its published exact size and MD5;
- all and only current `_16k.zip` objects appear in the configuration;
- every selected archive matches official name, size, MD5 and content URL;
- the exact selected count and total bytes reconcile;
- all unknown audio properties and the licence conflict remain explicit.

## Scope boundary

Day 26 may query metadata and write a portable verification receipt. It does
not download the PDF or audio archives, extract or decode files, choose a
channel, create a noise manifest, augment pump audio, train a model, calculate
MIMII metrics, access target/final roles or establish noise robustness.

## Next gate

A separate acquisition gate must check free space, download every selected
archive reproducibly, verify published MD5 plus local SHA-256, extract safely,
audit actual audio and freeze a non-leaking channel/segment manifest. Until
then, no DEMAND sample has the `augmentation_noise_train_only` role.
