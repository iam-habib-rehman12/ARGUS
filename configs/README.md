# Configuration governance

All experimental choices that can affect a result belong in versioned
configuration. Personal absolute paths, secrets, and machine-specific cache
locations do not.

Directory roles:

- `data/`: official source records and acquisition expectations;
- `preprocessing/`: waveform, windowing, resampling, and feature settings;
- `models/`: model and scoring parameters;
- `experiments/`: complete experiment compositions and seeds;
- `splits/`: split-policy settings and frozen split identifiers.

`repository_policy.toml` is the executable Day 2 policy for what Git may
track. Configuration-specific rules are documented in
`docs/configuration_policy.md`.
