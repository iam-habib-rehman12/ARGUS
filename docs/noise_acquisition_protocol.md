# Day 27 DEMAND archive-acquisition protocol

## Question

Can every prospectively selected DEMAND 16 kHz archive be acquired and
published locally with exact content identity and safe extraction, without
silently turning extracted audio into training data?

## Frozen input

Day 27 consumes the accepted Day 26 source configuration and receipt by exact
SHA-256. It may acquire all and only the 17 official API objects already
selected by the `_16k.zip` rule. It cannot add, remove or choose environments
after model results are observed.

## Fail-closed sequence

1. Verify the accepted Day 26 source configuration and receipt identities.
2. Require free space for all missing compressed bytes plus a 5 GiB reserve.
3. Use at most four concurrent archive transfers and hold one exclusive lock
   per archive during transfer or verification.
4. Download from the frozen official HTTPS content URL into a resumable
   `.part` file.
5. Publish the final archive only after exact published byte size and MD5 pass.
6. Calculate a local SHA-256 for every accepted archive.
7. Reject unsafe ZIP paths, symbolic links, case collisions and CRC failures.
8. Sum observed uncompressed bytes and require that total plus the reserve
   before extraction.
9. Extract each archive into its own staging tree and atomically publish it;
   never overwrite an existing tree.
10. Reconcile every extracted relative path, size and CRC with its ZIP member,
    calculate per-file SHA-256, and retain a deterministic tree fingerprint.
11. Write one portable receipt only after all 17 archives pass.

Existing final archives may be reused only after exact size and MD5
verification. Existing extraction trees may be reused only after the complete
path/size/CRC/SHA tree verification. A handled failure does not publish a
receipt asserting completion.

## Evidence boundary

The Day 27 receipt is archive and extraction evidence. A `.wav` suffix proves
only a supplied file type; the command does not decode waveforms or establish
sample rate, channels, duration, clipping, semantic suitability, independence
or permission for augmentation. No extracted file receives the
`augmentation_noise_train_only` role today.

Day 27 cannot augment pump audio, train or select B5, fit a threshold, compute
MIMII metrics, access target/final roles, claim robustness or authorize DEMAND
redistribution. Those remain blocked by the separate audio audit and admitted
noise-manifest gate.
