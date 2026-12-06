# PumpGuard Edge
## Complete Project Learning Handbook

**Argus**\
Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring

Mehran University of Engineering & Technology, Jamshoro\
Department of Computer Systems Engineering · Undergraduate Final Year Project · Group 04

**Version 1.0 · 30 November 2026**\
Repository evidence anchor `fe9262d0eed1698c8d1e0363fb79a3537b610db8`

This handbook uses *PumpGuard Edge* as its learning title. The submitted proposal and the controlling Project Specification Document (PSD) use **Argus**. Pumps are the first research benchmark. The formal project scope is machine monitoring.

<!-- frontmatter-end -->

## How to study this handbook

Read Parts I–III to understand the problem, signal and data boundary. Work through Parts IV–VI with pencil and paper to connect training, scoring and evidence. Use Parts VII–VIII to trace a possible deployment and Part X to practise defending each claim. The equations and worked examples are teaching exercises unless the text attributes a value to a saved artifact.

| Evidence label | Meaning in this handbook |
| --- | --- |
| **A · Verified current state** | A claim supported by inspected source, a saved artifact, or an attributable record. Verification is limited to what the cited item establishes. A verified software capability may have generated-only inputs. |
| **B · Preliminary or unverified** | A historical observation with design or provenance limitations, an unresolved discrepancy, or a claim without sufficient supporting evidence. |
| **C · Planned future work** | A specified or proposed capability, measurement, or study awaiting implementation or execution. |

Repository paths are relative to the Argus root. Evidence citations such as [R1] and literature citations such as [L1] resolve in the References. FYP documents and papers in the adjacent project folder were read locally. No protected data, private admitted packages, model caches, or runtime state bundles were opened. Saved development reports and their scope are described without running builders, experiments, or model evaluations.

# Part I · Understanding the project

## Chapter 1 · What exactly is PumpGuard Edge?

**Intuition.** A pump often develops a recognisable acoustic pattern. A listener may notice a new rattle, unusual rhythm, or broadband hiss. Industrial condition monitoring measures changes over time so staff can decide which equipment needs attention. Acoustic monitoring uses airborne sound and can be installed without contact with the machine. Predictive maintenance is the broader maintenance strategy of acting on condition information before disruptions. Argus contributes an acoustic indicator to that process. [R1, L7]

**Engineering.** A microphone digitises sound. The research pipeline turns two-second windows into numerical features, learns patterns from source-domain healthy examples, and reduces window scores to a recording score. In a future system a threshold would trigger an event. Pumps are useful for a first benchmark because MIMII DUE supplies a governed pump subset with source and shifted target conditions. Pump sound also illustrates ambiguity: a healthy change in flow or speed may change the signature. [R1–R3]

**Mathematics.** A conventional multiclass classifier maps an input to one of several learned labels. Here the model produces a real-valued unusualness score, written as s(x) for input x. Higher values indicate stronger evidence of unusual sound relative to the fitted normal representation. For example, if a teaching threshold is 10, scores 8 and 13 lead to normal and unusual outputs respectively. Neither score specifies which component produced the sound.

**Research.** The test is whether controlled augmentation, source-only domain-generalised learning and compression can improve or preserve useful detection under specified shifts, with acceptable operating-point errors and edge cost. A causal claim requires a comparison that changes one factor at a time. Deployment feasibility requires measurements on a named device with the frozen frontend, model and decision rule. [R1, R10]

**One sentence.** Argus learns normal machine acoustics and flags unusual sound for inspection while studying noise, domain shift and low-cost edge inference.

**Thirty seconds.** A healthy pump sounds different as its environment or operating point changes. We learn source-normal patterns, then use a recording score to decide when to recommend inspection. We have built the data pipeline and measured development baselines. We are preparing controlled tests of robustness and will measure deployment cost after freezing the model.

**Two minutes.** Start with a healthy pump next to a second machine that switches on. A detector can confuse that environmental change with a fault. We divide recordings by role before making windows, turn 16 kHz audio into log-mel features, and compare simpler baselines with a compact CNN. The CNN learns section information from normal audio. At scoring time it measures how far the embedding lies from the known section’s normal reference. Our past augmentation study produced mixed source-development results and also changed how the normal reference was fitted. Our next design controls that choice and keeps the same development panel and seeds across arms. Future deployment adds a microphone loop, compressed inference and an inspection event. It will require separate measurement of detection and runtime behaviour.

**Five minutes.** Allow about one minute each for motivation and the claim boundary, the data split and audio frontend, normal-reference learning and baselines, what the saved results can support, and the planned paired and edge validation. In the fourth minute, give the clean ROC-AUC and pAUC movements from Chapter 23 together. In the fifth, describe the staged approvals and why held-out target results remain unavailable. Chapter 37 supplies the full presentation sequence.

**Technical explanation.** The current B5 frontend maps each two-second PCM window to a 198 × 64 matrix. A 1 × 198 × 64 standardised tensor enters a depthwise-separable section encoder. Its 128-dimensional representation is scored against a shrinkage covariance reference learned from training-normal embeddings. The adopted decision rule averages five window scores and applies a threshold fit on clean source calibration normals. The paired experimental design freezes two separate sets of states per seed. [R4, R5, R10]

## Chapter 2 · The actual problem

**Intuition.** Normal operation includes permitted variation. A pump at a new flow rate can still be healthy, and a door slam can sound unusual without changing the pump. Abnormal means the benchmark labels the recording anomalous or the machine behaviour differs from what is expected. A model’s unusual flag is a third thing, an inference that can disagree with either.

| Learning regime | Signal used to fit | Pump example |
| --- | --- | --- |
| Supervised classification | Examples with explicit class labels | Fit a model to labelled fault types and healthy audio. |
| Unsupervised learning | Structure in unlabelled inputs | Learn clusters of acoustic patterns, then examine sparse groups. |
| Normal-only or one-class detection | A nominal cohort curated as healthy | Fit an OCSVM boundary or normal covariance reference. |
| Semi-supervised anomaly detection | Terminology varies. Often known normals with limited anomaly labels, or a few labels with unlabelled inputs | Use healthy audio for fitting and separate labelled development data to choose a configuration. |

*Table 1. Learning regimes and what their labels support.*

**Engineering.** Fault recordings are rare, costly to label and may represent only certain mechanisms. Artificially inducing damage is outside the project’s scope. Use benchmark anomaly labels for approved selection and evaluation. B5 also receives section targets on healthy training windows, so its representation learning is supervised by metadata while the anomaly model is trained on normals only. [R1, R3, R5]

**Mathematics.** Let p(x | healthy) denote the distribution of observed acoustics for healthy operation. A hospital corridor, a pump room and a changed microphone gain can all give different healthy distributions. If the training distribution yields scores near 5 and a shifted healthy cohort yields scores near 11, a frozen threshold of 10 raises false alarms even though the machine condition remains healthy. A threshold classifies scores into operational decisions. It does not identify the physical cause of a sound.

**Research.** Classification performance requires adequate coverage of every class to support label-specific claims. Anomaly detection models a reference and can in principle flag unfamiliar departures. It can still miss departures close to that reference or flag a mixture of normal regimes. A valid split isolates identities and lineage at the largest meaningful unit so the comparison measures transfer rather than recognises a recording. [R1, R3, L5]

## Chapter 3 · Research question, objectives and research gap

**Intuition.** “Can we build a sound detector?” is an engineering question. The research question asks which interventions change how it behaves, under which conditions and at what cost. The project asks whether augmentation, domain-generalised training and compression can produce a useful source-to-unseen anomaly detector on low-cost hardware. [R1]

**Engineering.** Noise robustness means behaviour remains useful as interfering sound changes. Domain generalisation (DG) means a frozen method transfers to a domain unavailable for training or tuning. Compression changes model representation or computation to fit resource constraints. The three stages interact: a narrow or low-precision embedding can suppress background variability or erase weak anomaly cues. Keep the data roles, features, metrics and device settings fixed when isolating interventions.

| Research claim from PSD | Comparison that could support it | Observation that would weaken it |
| --- | --- | --- |
| H1 · Noise augmentation helps | Paired plain vs augmented training with matched clean references | Noise benefit absent or inconsistent, clean performance or FPR worsens |
| H2 · DG ingredients add transfer | Ordinary training vs balanced sampling and compactness, under authorised unseen domains | Gain limited to a section or seed, or source sensitivity deteriorates |
| H3/H4 · Representation and scoring matter | Strong simpler references vs compact representation, then frozen score ablations | Simpler method matches it, or improvement depends on a reporting cell |
| H5/H6 · Compression and threshold transfer | Frozen FP32/export/INT8 comparison and alert rate on untouched normal sessions | Ranking, alerts or resource gains fall outside adopted bounds |

*Table 2. Testable claims, comparators and outcomes that weaken them.*

**Mathematics.** Define a paired difference Δ = M(treatment) − M(control), where M is the same endpoint on the same observations. For AUC values 0.63 and 0.60, Δ = 0.03, or three percentage points. For a metric where smaller is better such as false alarms per hour, report its direction explicitly. One point estimate does not establish that future observations share the effect.

**Research.** Read the literature for the train/test domain boundary, available labels, what changes between arms and deployability measurements. Prior work already studies machine acoustics, domain shift and pretrained representations. A plausible contribution is a well-controlled and transparently bounded robustness-to-deployment study, including negative findings. The implemented pipeline, event architecture and reproducibility tooling are engineering contributions. Useful research evidence remains contingent on protocol, comparators, and results. [R1, L1–L9]

# Part II · Audio fundamentals

## Chapter 4 · Understanding sound

**Intuition.** Sound is variation in pressure through a medium. Frequency counts cycles per second, amplitude describes the magnitude, and phase gives a cycle’s position relative to a reference. Two similar tones in phase reinforce one another. Out-of-phase tones can cancel at the microphone. Wavelength is the distance travelled in one cycle.

$$
\lambda = \frac{c}{f}, \qquad f_{\mathrm{Nyquist}} = \frac{f_s}{2}
$$

**Mathematics.** Here λ is wavelength, c is sound speed, f is tone frequency and fₛ is sampling rate. At an assumed c = 343 m/s, a 1 kHz tone has wavelength 0.343 m. At fₛ = 16,000 Hz the Nyquist frequency is 8,000 Hz. Ideal reconstruction requires a band-limited signal below that limit. A 10 kHz tone sampled at 16 kHz aliases to an apparent 6 kHz tone if filtering fails. An anti-alias filter reduces above-band energy before conversion or decimation.

**Engineering.** Sampling takes measurements at regular times. Bit depth sets discrete amplitude levels. Signed 16-bit PCM represents values from −32,768 through 32,767. The project divides by 32,768, so a value of 16,384 is stored as 0.5. Clipping occurs when the recording chain cannot represent the input and saturates. A digital endpoint is a review flag and can have multiple causes. WAV is a container that can carry PCM. Lossy formats may alter the cues used by the detector. Mono captures one signal and stereo captures two simultaneous channels. The primary path requires mono PCM WAV at exactly 16 kHz. [R3, R4]

$$
\mathrm{SNR}_{\mathrm{dB}} = 20\log_{10}\!\left(\frac{r_s}{r_n}\right)
$$

Here rₛ and rₙ are the root-mean-square (RMS) amplitudes of signal and noise measured over the same duration and in the same units. RMS measures typical magnitude via square, average and square root. For rₛ = 0.2 and rₙ = 0.02, their ratio is 10 and SNR is 20 dB. The factor 20 follows from power being proportional to squared amplitude. Relative digital amplitude and calibrated acoustic sound-pressure level use different references.

**Research.** A sensor’s frequency response, gain control and distance can change scores. If speed changes shift harmonics, discarding high-frequency content may remove a useful cue. A laboratory SNR uses a known added waveform. Real background in a recording is typically inseparable from the machine at capture. Chapter 16 derives the project’s incremental SNR.

## Chapter 5 · Digital signal processing

**Intuition.** A waveform shows when sound pressure changes. A spectrum shows which frequencies contribute. A spectrogram shows how that contribution changes over time. The same pump may have stable harmonics and occasional short tones. One Fourier transform over ten seconds can hide when those short tones occur.

| Representation | How it works | When useful in Argus |
| --- | --- | --- |
| DFT computed with FFT | Decomposes one frame into frequency bins. FFT is an efficient algorithm for the DFT. | Inspect harmonics in a stable frame |
| STFT and power spectrogram | Repeats the DFT on successive tapered frames and stores their powers | Track harmonics, transients and changing noise |
| Mel spectrogram and log-mel | Combines spectral bins via triangular filters, then optionally applies a log | Compact time–band input for B5 |
| MFCC | Applies a cosine transform to log-mel bands | Compact summary of spectral envelope for classical features |

*Table 3. Spectral representations.*

$$
X[t,k]=\sum_{n=0}^{L-1}x[tH+n]w[n]e^{-j2\pi kn/N}
$$

**Mathematics.** x is sampled audio, t is frame index, n indexes the L frame samples, H is the hop, w is a taper, k is the frequency bin, N is FFT length and j is the imaginary unit. With a rectangular four-sample frame [1, 0, −1, 0] and N = 4, bin k = 1 gives 2 and DC gives 0. The project uses a periodic Hann taper, which lowers the edges of each frame to reduce spectral leakage from discontinuities. Windowing spreads a tone over nearby bins even with tapering.

$$
P[t,k]=\frac{|X[t,k]|^2}{\sum_n w[n]^2},\qquad
D[t,b]=10\log_{10}\!\left(\frac{\max(\epsilon,\sum_k F[b,k]P[t,k])}{P_0}\right)
$$

P is normalised spectral power, F is the triangular mel filter bank, b is the mel-band index, ε is the power floor and P₀ is the reference power. Illustratively a bin magnitude of 2 with window energy 2 yields power 2. A band with weighted total 0.01 and reference 1 yields −20 dB. The HTK scale is logarithmic above low frequencies, using `2595 log10(1 + f/700)`, where f is in Hz. At 700 Hz the mapping yields about 781 mel. Filters have denser spacing at low frequencies. The DCT-II mixes the log-band vector into cosine coefficients. A flat input across all bands concentrates energy in coefficient zero, assuming the orthonormal basis.

**Engineering.** `power_spectrogram`, `mel_filterbank`, `log_mel_spectrogram` and `mfcc_from_log_mel` in `src/argus/features/logmel.py` implement the transformations. The handcrafted vector stores mean and population standard deviation for 64 log-mel bands, 13 MFCCs and six frame descriptors: RMS, zero-crossing rate, centroid, bandwidth, rolloff and flatness. This yields 2 × (64 + 13 + 6) = 166 features. Zero-crossing rate measures sign changes, centroid is the power-weighted frequency centre, bandwidth is spread, rolloff is the frequency below which the chosen fraction of power lies, and flatness compares geometric with arithmetic mean spectral power. [R4]

**Research.** A larger FFT interpolates the frequency grid while the true ability to resolve close tones is constrained by frame duration and window shape. Mel pooling trades harmonic detail for compactness. Time averaging loses the temporal location of transients, which is one reason for evaluating a CNN on the full matrix.

## Chapter 6 · Audio preprocessing in PumpGuard Edge

**A · Implemented.** `decode_verified_waveform` in `src/argus/audio/waveform.py` takes an audited identity and waveform spec, checks byte identity and decoding requirements, and returns a waveform with metadata. The route rejects a stereo or off-rate file. An eventual edge adapter may downmix and resample using an anti-aliasing filter if its behaviour is explicitly benchmarked and versioned. The historical benchmark decodes exact-rate mono PCM and does not apply such a conversion. [R4]

| Parameter | Current value | Engineering effect |
| --- | --- | --- |
| PCM scaling | int16 ÷ 32,768, float32 samples | Fixed digital scale preserves global gain differences |
| Recording framing | 2 s length, 2 s hop, drop incomplete tail | 10 s yields five windows; overlap changes cadence and dependence |
| STFT framing | 400 samples, 160 hop, periodic Hann | 25 ms frames every 10 ms; longer frames trade time for frequency resolution |
| FFT | 1,024 samples | 513 real-frequency bins spaced 15.625 Hz |
| Mel/log | 64 HTK bands, 0–8 kHz, power floor 10⁻¹⁰, reference 1 | Smaller matrices save compute but mix spectral detail |
| Frontend and B5 scale | No centring or frame padding; B5 fits per-mel train mean and SD | Different edge conventions shift the embedding even with identical weights |

*Table 4. Frozen frontend settings and their consequences. Configurations record choices without establishing that these settings are optimal.*

$$
T=1+\left\lfloor\frac{S-L}{H}\right\rfloor
$$

With S = 32,000 samples in the model window, frame length L = 400 and hop H = 160, T = 198 complete frames. This formula assumes S ≥ L and no time-axis padding. Zero extension within an FFT of 1,024 points does not add STFT frames. `calculate_window_bounds` first establishes sample intervals in each parent. `frame_samples` then produces short analysis frames within each window. [R4]

Figure 1. From audited PCM to the B5 input.

```mermaid
flowchart LR
  A["Verified PCM waveform"] --> B["Two-second windows"]
  B --> C["Hann + real FFT"]
  C --> D["Mel power + log"]
  D --> E["Train-fitted scaling"]
```

**Code reading.** `extract_logmel_matrix` in `src/argus/features/logmel_cache.py` emits the time-by-mel feature matrix. The listing below shows the actual implementation from the evidence anchor. [R4]

```python
def extract_logmel_matrix(
    samples: np.ndarray, feature_spec: FeatureSpec, kernel: LogMelKernel
) -> np.ndarray:
    """Calculate one float64 matrix using the frozen Day 9 conventions."""

    frames = frame_samples(
        samples, feature_spec.window_length_samples, feature_spec.hop_length_samples
    )
    transformed = np.fft.rfft(
        frames * kernel.analysis_window, n=feature_spec.n_fft, axis=1
    )
    power = (np.abs(transformed) ** 2) / kernel.analysis_window_energy
    mel_power = power @ kernel.mel_filters.T
    matrix = 10.0 * np.log10(np.maximum(mel_power, feature_spec.minimum_power))
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (198, 64) or not np.all(np.isfinite(matrix)):
        raise ValueError("Day 21 log-mel matrix is invalid")
    return matrix
```

**Study the contract.** Feed a known synthetic tone into the kernel and predict its matrix shape before inspecting values. Test exact-edge lengths, nonfinite data and off-rate audio with role-safe fixtures. For inference parity compare tensors from the same permissible input under both frontends, preserving axis order, log floor and normaliser. A shape match alone cannot catch a one-bin mel displacement. The historical cache stores [14,700, 198, 64] little-endian float32 values under ignored outputs plus a lineage table. Its validated construction is historical evidence. The current restricted route requires its own inputs, admission and lineage checks. [R3, R4, R10]

# Part III · Datasets and research validity

## Chapter 7 · Industrial acoustic datasets

**Intuition.** A dataset is an organised body of recordings and metadata. Provenance records who produced it, which version was used and how the local bytes were obtained. A recording ID identifies one file or parent recording within a controlled namespace. A section describes a benchmark subgroup. A physical machine or session may contribute several files. Treat these relationships as unknown when the metadata cannot establish them.

| Source | What it provides | Argus status |
| --- | --- | --- |
| MIMII DUE and DCASE 2021 development archive | Industrial sounds with source and shifted target conditions | **A** Primary pump benchmark. DUE is provenance and the DCASE 2021 record is the archive transfer source. Published CC BY-NC-SA 4.0. |
| Original MIMII | Industrial operating sounds including pumps, fans, valves and slide rails | **C** Secondary candidate. The DCASE 2020 adapter is fixture-tested. Confirm version, licence and role mapping before use. |
| MIMII DG | Benchmark focused on generalisation to domain shifts | **C** Candidate for separate source-only transfer validation. Re-verify archive and licence before use. |
| DCASE 2025/2026 | First-shot machine transfer and a noise-aware setting with synchronised near/far microphones | **C** Context and optional extension. No two-channel pipeline is evidenced. |
| DEMAND | Environmental noise, with multiple channels that can share a recording environment | **A/B** Governed noise source with dated administrative checks. Licence prose/API discrepancy remains documented. |

*Table 5. Dataset scope and evidence status. [R1–R3, L1–L6]*

**Engineering.** The historical DUE pump inventory audited 4,209 ten-second PCM recordings at 16 kHz. The filename counts were 3,609 normal and 600 anomaly. The source registry binds the pump ZIP size and published MD5, then local file SHA-256 distinguishes byte identity. Licence conditions apply independently of code licensing. DEMAND records differing licence statements and the repository uses CC BY-SA 3.0 conservatively for project compliance with controlled private use. [R2, R3]

**Mathematics.** At 16 kHz, ten seconds yields 160,000 samples. Five disjoint 32,000-sample windows exhaust the decoded waveform. This count describes the frontend, while the number of independent recording sessions may be much smaller. If 20 files share one long capture, the physical coverage could be closer to one session than twenty.

**Research.** DUE permits studying source-to-target conditions with controlled roles. DCASE challenge protocols can allow target normals in settings that differ from the source-only project claim. When adapting first-shot or DG evaluation, report precisely what target metadata, audio and statistics were available. Literature or dataset names alone do not establish equivalence. [R1, L2, L3, L5]

## Chapter 8 · Dataset preparation and data leakage

**Intuition.** If the training set contains the first half of a recording and testing contains the second, the model can recognise the capture rather than generalise. The same problem arises with repeated sessions, near-duplicates, shared machine traits and shared noise parents. Exact hashes catch identical bytes. They cannot find different encodings of the same sound or establish independent physical groups.

| Data role | Intended purpose |
| --- | --- |
| `model_train_source_normal` | Fit features that require learned statistics, train the encoder, and fit normal references |
| `model_selection_source` | Labelled source-development comparison under an approved finite protocol |
| `threshold_calibration_source` | Clean source normals fit the detector threshold; historical labelled diagnostics are qualified |
| `normal_validation_source` | Protected normal-validation cohort |
| `reserved_target_adaptation_normal` | Protected for a separately governed adaptation branch |
| `final_source_test` and `final_target_test` | Protected until the governed final-test stage, separate source and target reporting |

*Table 6. Role boundaries. The current stage requires its specific role and permission bindings. [R3, R10]*

**Engineering.** `build_split_rows` in `src/argus/data/split.py` builds deterministic assignments from configured quotas, identities and source ranks. `assignment_key` provides seed-bound deterministic ordering. `validate_group_role_exclusivity`, `validate_known_lineage_exclusivity`, `authorize_operation` and `validate_derivative_records` in `src/argus/data/leakage.py` enforce scope and identity. For training and development derivatives preserve parent ID, byte hash and sample bounds and validate before writing. A matching split hash detects changes to the saved assignment. A clean tree and a locked environment identify the executable version. [R3]

**Mathematics.** Group exclusivity can be stated as an empty intersection between disallowed role sets of known group IDs. If training contains groups A and B and selection contains groups B and C, the shared group is B and independence is compromised. If “unknown” is treated as a new fake ID per window, an empty intersection becomes meaningless. Keep unknown explicitly recorded.

**Research.** Preserve all windows from a source recording together and use larger physical/session groups when supported. Noise archive grouping reduces leakage between channels and crops. Section membership and known identity overlap controls are stronger than file-level checks alone, yet unknown physical parent/session relationships remain a limit on independent-sample inference. Never treat seed changes as independent test populations. [R3, R10]

## Chapter 9 · The project data pipeline

Figure 2. Data flow and role boundary.

```mermaid
flowchart TD
  A["Dataset discovery + archive receipt"] --> B["Manifest + decoded audit"]
  B --> C["Deterministic split + leakage checks"]
  C --> D["Permitted WAV + sample bounds"]
  C --> P["Protected roles remain sealed"]
  D --> E["Features + lineage-bound cache"]
  E --> F["Training / calibration / role-scoped scoring"]
  F --> G["Recording scores + development metrics"]
```

**Intuition.** The manifest tells you what exists, the split tells you which use is allowed, the cache holds a repeated calculation, and the score table captures what the model output for a defined role. The four objects answer different questions.

**Engineering.** `scripts/build_manifest.py` enters `generate_manifest` and `build_manifest_rows` in `src/argus/data/manifest.py`. The source spec points to audited acquisition and names rules for section/domain/condition parsing. The resulting rows pin identity, size, SHA-256 and available lineage. `scripts/audit_audio.py` and the audio audit module establish decoding evidence; `scripts/build_split.py` calls `generate_split` to emit assignments and metadata. `scripts/check_leakage.py` builds a policy report. The historical feature/cache builders use those identities to decode, window and emit log-mel or handcrafted features. Classical or CNN runners consume the known training/selection/calibration inputs appropriate to their protocol. [R2–R5]

**Code reading.** The deterministic split ordering is implemented as follows. Inputs are the declared seed and file identity, and the output is a stable string ordering key. A useful fixture checks repeatability and shows that changing the seed changes a controlled ordering without bypassing quotas. Stable ordering depends on the parser’s identity contract. [R3]

```python
def assignment_key(seed: str, file_id: str) -> str:
    """Return the frozen deterministic rank key for one recording."""

    return hashlib.sha256(f"{seed}\0{file_id}".encode("utf-8")).hexdigest()
```

**Mathematics.** The historical Day 21 development cohort contains 2,700 training, 120 selection and 120 calibration recordings. Multiplying 2,940 × 5 yields 14,700 matrices. Multiplying by 198 × 64 × 4 byte values gives 745,113,600 payload bytes, plus the NPY header. The prospective B5 waveform verification used a smaller calibration subset of 60 clean normals, giving 2,880 parents and 14,400 windows. [R4, R10]

**Research.** Each lineage row must identify a reproducible source interval. A saved manifest with original hashes allows verification of identity. A complete experiment also needs provenance for the producing code, fitted state or replay recipe, scope and authorisation. Chapter 23 uses this distinction to interpret historical outputs and the later paired runner.

# Part IV · Machine learning and anomaly detection

## Chapter 10 · Machine-learning foundations

**Intuition.** A feature is a measurable description of a signal. On a pump spectrogram, the intensity around a band can be a feature. A label is information given during fitting or evaluation. A training routine adjusts parameters. Validation informs decisions within a controlled scope. Testing estimates performance after choices are frozen. Generalisation is how well what was learned carries over to new examples or conditions.

**Engineering.** In B5, features are log-mel values and section labels drive encoder training. The weights are fitted parameters. Embedding width, training length, learning rate and weight decay are hyperparameters specified outside the fitting loop. A random seed determines initialisation and ordering through pseudo-random state. AdamW uses running moments of gradients and decoupled weight decay. Regularisation restrains model behaviour, for example by shrinking weights. An embedding is a vector learned to organise useful differences. [R5]

$$
J=-\frac{1}{m}\sum_{i=1}^{m}\log p_i(y_i),\qquad
\theta_{\mathrm{next}}=\theta-\eta\nabla_\theta J
$$

**Mathematics.** J is mean multiclass cross-entropy over m training examples. yᵢ is the true section and pᵢ(yᵢ) is the predicted probability for it. For one example, 0.8 gives loss about 0.223 while 0.2 gives 1.609. In the gradient-descent illustration, θ is the parameter vector, η is step size and ∇J is the gradient. A scalar θ of 2, gradient 3 and η of 0.1 give 1.7. The second expression describes a simple gradient step. B5 uses AdamW’s adaptive update.

Figure 3. B5 training and the inference representation.

```mermaid
flowchart LR
  A["Normal log-mel + section"] --> B["Train-only per-mel statistics"]
  B --> C["Section encoder + classifier"]
  C --> D["Cross-entropy and AdamW"]
  C --> E["128-D embedding for scoring"]
```

**Research.** Underfitting means the model misses learnable structure. Overfitting means it follows idiosyncrasies such as the source room or microphone. Bias is systematic error in the learned rule and variance is sensitivity to the training sample or run. Low section loss shows the encoder learned section separation. Check anomaly ranking and threshold behaviour independently because a section shortcut can be highly predictive during training.

## Chapter 11 · One-Class SVM

**Intuition.** A support vector is a fitted example with a nonzero contribution to the boundary. A kernel measures similarity in an implicit feature space. A One-Class Support Vector Machine (OCSVM) uses many typical observations to carve out a region of normality. An unfamiliar acoustic feature combination may fall outside that region.

$$
K(u,v)=e^{-\gamma\lVert u-v\rVert^2},\qquad
s(x)=\rho-\sum_i\alpha_i K(z_i,x)
$$

**Mathematics.** u and v are standardised feature vectors, γ sets locality, zᵢ are support vectors, αᵢ are learned weights, and ρ is the offset. If squared distance is 4 and γ is 0.5, similarity is e⁻² ≈ 0.135. If the weighted sum of similarities is 0.4 and ρ = 0.6, the anomaly score is 0.2. This is the negative of the decision function. The parameter ν bounds the theoretical training outlier fraction from above and the support vector fraction from below under standard ν-OCSVM conditions. It does not choose the deployed alert rate.

**Engineering.** `fit_section_models` and `score_role_recordings` in `src/argus/models/ocsvm.py` standardise the 166 coordinates using section-specific training statistics, fit RBF models and aggregate five signed window scores. The configuration searches ν ∈ {0.01, 0.05, 0.1} and γ multipliers {0.5, 1, 2} divided by 166, choosing macro-section ROC-AUC with documented tie-breaking. Threshold calibration uses clean source normal recordings. [R5, R6]

**Research.** The method uses engineered features and can fit curved normal regions. Score evaluation costs depend on the number of support vectors and the vector width. Feature scaling can dominate RBF distances. A small γ may smooth away irregular structure, while a large γ can form isolated islands and flag legitimate variations. B1 recorded source-selection ROC-AUC 0.5947, pAUC 0.5819 and 2 false positives among 60 normals. The same selection split was used for hyperparameter choice. [R6]

## Chapter 12 · Autoencoders

**Intuition.** An autoencoder compresses a description and tries to reconstruct it. The encoder makes the compressed representation, the latent space holds that vector, and the decoder expands it. A 16-value bottleneck may force the model to retain recurring structure from 166 inputs. An unusual element can be lost and increase reconstruction error.

$$
z=e_\phi(x),\qquad \hat{x}=d_\psi(z),\qquad
s(x)=\frac{1}{d}\sum_{j=1}^{d}(x_j-\hat{x}_j)^2
$$

**Mathematics.** x is a standardised d-coordinate input, z is the latent vector, the encoder e and decoder d are parameterised by φ and ψ respectively, and x̂ is the reconstruction. For x = [1, 3] and x̂ = [1.5, 2], the score is (0.25 + 1)/2 = 0.625. This mean squared error assumes that squared residuals in the standardised coordinates are a useful proxy for unusualness. A few coordinates with large residuals can dominate it.

**Engineering.** `fit_training_standardizer` and `train_autoencoder` in `src/argus/models/autoencoder.py` fit a section-level feature standardiser and an `MLPRegressor` with mirrored 64 → 16 → 64 hidden layers. Inputs and targets are the same training features. Adam runs the configured 50 iterations, with no early stopping. The development controller averages window reconstruction MSE and uses the calibrated higher-is-more-unusual rule. This is the dense B3 baseline. [R5, R6]

**Research.** The model can reconstruct anomalies if its decoder generalises smoothly near an anomaly, or if it learns an almost-identity mapping. Widening the bottleneck can help reconstruction while reducing score separation. Poor healthy coverage can also produce high errors on valid normal regimes. Day 20 residual diagnostics point to where errors accumulate in the representation. A residual attributed to a feature family cannot identify a mechanical cause. B3’s source-selection pAUC near 0.51 and recall 0.15 are reasons to examine operating-point behaviour and compare simple baselines. [R6]

## Chapter 13 · Compact CNN

**Intuition.** A convolution slides a small set of weights across a spectrogram, responding to local patterns. The same detector can recognise a harmonic edge or short burst in different positions. A channel stores one kind of response. A feature map is the resulting grid. Stride determines step size, padding determines how the boundary is handled, and receptive field is the part of the input that can influence a feature.

$$
K_{\mathrm{dense}}=k^2 C_{\mathrm{in}}C_{\mathrm{out}},\qquad
K_{\mathrm{sep}}=k^2C_{\mathrm{in}}+C_{\mathrm{in}}C_{\mathrm{out}}
$$

**Mathematics.** K counts convolution weights excluding bias. k is square kernel width. Cᵢₙ and Cₒᵤₜ count input and output channels. A dense 3 × 3 conversion from 16 to 24 channels uses 3,456 weights. Depthwise convolution applies one filter per input channel and pointwise convolution mixes channels, using 144 + 384 = 528 weights. Multiply by the output spatial area for a simplified MAC estimate at a common output size. Stacked strides expand the receptive field and reduce resolution, so a brief weak cue can be diluted.

**Engineering.** `CompactSectionEncoder` in `src/argus/models/compact_cnn.py` has a stride-2, 16-channel stem, six depthwise-separable blocks to widths 24, 32, 48, 64, 96 and 128, batch normalisation, ReLU6, global average pooling, a 128-dimensional embedding, and a 3-class section head. Batch normalisation uses batch statistics in training and stored running moments in evaluation. ReLU6 clips activations to [0, 6]. Training accepts [batch, 1, 198, 64] and section targets from normal recordings. Scoring uses the embedding before the classifier. [R5]

**Code reading.** The forward pass returns logits and embeddings for different downstream consumers. A generated test should pass a [batch, 1, 198, 64] tensor, verify both output shapes, and reject a swapped mel/time axis. Exported inference should preserve a separate input-shape contract because tracing skips the Python shape guard. [R5]

```python
    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing():
            expected = (1, self.time_frames, self.mel_bins)
            if values.ndim != 4 or tuple(values.shape[1:]) != expected:
                raise ValueError(f"CNN input must have shape (batch, {expected})")
        encoded = self.blocks(self.stem(values))
        pooled = self.pool(encoded).flatten(1)
        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)
        return logits, embedding
```

**Research.** The configured training model reconciles analytically to 45,131 trainable parameters, including the 387-parameter classifier. BatchNorm running buffers, frontend, normaliser and section covariance state are separate costs. A smaller network can learn useful invariances or become underpowered. A synthetic MAC count is a model-complexity estimate and ignores frontend work, runtime kernel choice and memory traffic. Day 23 used one fixed seed and returned mixed source-development evidence. [R5, R6, R9]

## Chapter 14 · Embedding-based anomaly detection

**Intuition.** An embedding places observations in a space where distances encode learned similarities. A pretrained encoder has already learned weights from some earlier task. Transfer learning reuses those weights. A frozen encoder keeps its weights fixed. Deterministically random initialisation also produces fixed outputs, but the features have never been learned from another dataset.

$$
d_M^2(z,\mu)=(z-\mu)^\top\Sigma^{-1}(z-\mu)
$$

**Mathematics.** z is an embedding, μ is a section mean, Σ is its covariance, and Σ⁻¹ is the precision matrix. Covariance describes how coordinates vary together. With residual [2, 2] and diagonal variances [4, 1], squared Mahalanobis distance is 1 + 4 = 5, while squared Euclidean distance is 8. A residual along a common direction counts less. Shrinkage blends sample covariance toward a well-conditioned target to stabilise inversion. Cosine similarity divides the dot product by both vector norms. For [2, 0] and [1, 1] it is about 0.707, which measures alignment and ignores positive scaling. A memory bank stores representative normal vectors and can score a new vector by nearest-neighbour distance.

**Engineering.** `fit_section_references` and `score_known_sections` in `src/argus/models/compact_cnn.py` fit and consume Ledoit–Wolf shrinkage references using embeddings for known sections. The classical Mahalanobis path in `src/argus/models/mahalanobis.py` uses 166 handcrafted coordinates. The B4 function `build_frozen_pretrained_encoder` in `src/argus/models/pretrained_embeddings.py` can bind a local checkpoint through its SHA-256. With no checkpoint in the archived B4 configuration, it initialises its compact topologies deterministically and freezes them. The two reports identify random-init weights. [R5, R8, R9]

**Research.** A valid pretrained comparison should give source, licence, exact architecture, checkpoint digest, loading coverage and preprocessing contract. Architecture names alone say nothing about learned weights. Distance estimates can be unstable with small support, sparse sections or domain shift. In that case a simpler covariance, tangent-space approach or a memory bank might be worth a preregistered comparison. For this project B4 results are admissible as random-feature controls with qualified provenance. [R8, L8, L9]

## Chapter 15 · Comparing the baselines

| Baseline | Learns from | Inference cost and assumptions | Main failure mode |
| --- | --- | --- | --- |
| B1 RBF OCSVM | Standardised normal features per section | Kernel comparisons to stored support vectors | Overfits feature scale or finds a boundary incompatible with shifted normals |
| B2 statistical checks and shrinkage distance | Normal feature moments or robust energy | Few summary operations or a quadratic form | One covariance misses a multimodal healthy regime |
| B3 dense autoencoder | Normal features and reconstruction target | Dense layers plus residual evaluation | Reconstructs anomalous inputs or misses valid normal variation |
| B4 frozen embedding controls | Fixed random topologies and fitted normal references | CNN forward plus distance | Features fail to represent anomaly cues; external weight claim requires provenance |
| B5 compact learned encoder | Source normals with section identity | Small CNN plus 128-D distance per window | Learns section shortcuts or misses anomalies near reference |

*Table 7. Baseline assumptions and failure modes. Use the method ID to disambiguate historical reports that reassign baseline labels.*

**Intuition.** A baseline is a comparison point. A more complex detector should justify itself against a cheap score built from RMS or a classical feature distance.

**Engineering.** B1, B3 and B5 share five-window recording aggregation and normal-only threshold fitting in their baseline protocols. Their representations and score scales differ. Compare metric rows for the same role and section. Saved artifacts in `results/baselines/` provide the role-specific counts and decision outcomes. [R5, R6]

**Mathematics.** Using AUC from the saved source-selection panel, B5 minus B1 is about +0.0344 and B5 minus shrinkage Mahalanobis is about −0.0014. The selection pooled ranking and low-FPR ranking are different objectives. False positives and recall at each separately calibrated threshold add another dimension.

**Research.** B5’s higher recall than the historical OCSVM on that panel coincides with a higher false-positive rate. Several methods were developed against the same cohort. The panel is useful for finding failure modes and planning a controlled test. Neither a small point gap nor visual ordering proves a winner. Chapter 23 reports exact evidence and Chapter 22 explains pairing. [R6]

# Part V · Noise robustness and domain generalisation

## Chapter 16 · Noise robustness

**Intuition.** A fan, conversation or nearby motor can obscure a sound cue from the pump. Additive noise is a waveform added to the measured signal. White noise has approximately flat spectral density across the band of interest. Coloured noise concentrates power unevenly, such as low-frequency energy from ventilation. Reverberation, clipping and gain changes require different models because simple addition cannot represent them well.

$$
\alpha=\frac{\mathrm{RMS}(x)}{\mathrm{RMS}(n)\,10^{q/20}},
\qquad y=x+\alpha n
$$

**Mathematics.** x is the original waveform, n is an aligned equal-length noise crop, q is requested SNR in dB, α is the noise gain and y is the mix. If signal RMS is 0.2, noise RMS is 0.1 and q is 6 dB, α is about 1.002. At −6 dB the scaled noise RMS is nearly twice the signal RMS. Both RMS values must be meaningful and finite. A common post-mix gain preserves the signal-to-added-component ratio. The original pump input can already contain ambient sound, so q denotes incremental noise relative to the full input.

Figure 4. Parent-safe augmentation flow.

```mermaid
flowchart LR
  A["Verify machine parent"] --> C["Mix full parent at target SNR"]
  B["Verify noise parent + crop"] --> C
  C --> D["Apply frozen sample bounds"]
  D --> E["Log-mel + crop lineage"]
```

**Engineering.** `mix_waveforms_at_snr` in `src/argus/audio/noise_augmentation.py` takes the machine waveform and noise crop, validates and measures the mix, and returns the mixture, scaled components and measurements. The calling pipeline carries source and crop provenance. `due_demand_augmentation.py` connects real-family adapters and deterministic draws. The paired design uses probability 0.5 and four levels −6/0/+6/+12 dB. Selecting a crop per full parent and epoch avoids artificially different noise at adjoining windows and records role, hash and sample bounds. Noise archive roles govern training versus reserved evaluation. [R7, R10]

**Research.** Training augmentation changes the examples used to fit. Testing with corruption measures degradation on a specified fixed panel. Pair the test mixes so the same source recording and noise realisation reach both arms. A controlled improvement with one pool and SNR profile supports only that scope. Over-strong augmentation can wash out weak anomaly cues or train invariance to a useful feature. Day 37 and the proposed matched-reference design address different comparisons. See Chapter 23.

## Chapter 17 · Domain shift

**Intuition.** Train a detector on a pump in a quiet room and move it to a tiled room with a different mount. It may suddenly issue alerts on healthy operation. The source domain contains the training conditions. The target domain contains changed conditions where the model must work. A domain may vary in location, operating load, sensor geometry or machine population.

**Engineering.** Distribution shift means some statistical property differs between train and use. Covariate shift specifically changes p(x) while keeping p(y | x) stable. In practice, if a noise-masked fault and a healthy condition produce the same observed spectrum, p(y | x) can change too. Environmental change can add noise or room effects. Operating-condition shift changes legitimate machine behaviour. Machine variation changes geometry or build.

| Strategy | Target information during fitting | Defensible claim |
| --- | --- | --- |
| Domain generalisation | None under the frozen source-only route | Transfer from source training to specified previously unseen conditions |
| Domain adaptation | Permitted target observations or statistics | Benefit after using a declared target support set |
| Source-only clean/noisy development | Source recordings with defined perturbations | Sensitivity to those perturbations on that development panel |

*Table 8. Domain generalisation, adaptation and source corruption. [R1, R3, L2, L5]*

**Mathematics.** Let pₛ and pₜ be source and target distributions. A detector with FPR 0.07 on source and 0.19 on target has a 0.12 absolute deterioration, measured at the frozen decision rule. Calibrating again with target normals produces a different study because target data now alter the decision rule.

**Research.** Invariance means preserving relevant evidence while reducing sensitivity to nuisance factors. If load variation overlaps with fault cues, forcing invariance to load can degrade detection. Explain the source and target roles and the limits of dataset metadata. ADR-003 and the current development policy keep adaptation distinct from source-only DG. Unseen physical-machine independence requires supported grouping rather than just the domain label. [R1, R3]

## Chapter 18 · Domain-generalisation methods

**Intuition.** Standard training can use shortcuts. If all recordings in one source section come from a single microphone setup, its noise texture may substitute for machine acoustics. A more balanced batch prevents frequent groups from dominating optimisation. A compact embedding can make true normal variation easier to score if nuisance cues occupy directions the model learns to suppress.

Figure 5. Implemented ingredients and the planned Model P comparison.

```mermaid
flowchart LR
  A["Source-normal windows + section IDs"] --> B["Section-balanced sampler"]
  B --> C["Encoder + section logits"]
  C --> D["Cross-entropy + centre compactness"]
  D --> E["Planned frozen transfer comparison"]
```

**Engineering.** `SectionBalancedBatchSampler` in `src/argus/models/domain_generalization.py` takes section-labelled eligible samples and generates deterministic, equal-section batches. A sample’s section is a benchmark grouping, so sampling by section alone cannot show coverage of independent environments. `SectionCenterCompactnessLoss` combines cross-entropy logits and squared distances to learnable section centres, with optional L2 normalisation. `tests/models/test_domain_generalization.py` exercises the components on generated inputs. The registry’s Model P comparison is prospective. No integrated real-trained Model P or unseen-domain result is evidenced. [R5, R9, R11]

$$
J=J_{\mathrm{CE}}+\lambda\frac{1}{m}\sum_{i=1}^{m}
\lVert \tilde{z}_i-\tilde{c}_{y_i}\rVert^2
$$

**Mathematics.** J is total loss, JCE section cross-entropy, λ the compactness coefficient, m batch size, z̃ᵢ the optionally normalised embedding, c̃ the corresponding centre and yᵢ the section class. If JCE = 0.8, mean squared distance is 0.4 and λ = 0.05, J = 0.82. Normalisation removes embedding magnitude from this penalty, making direction matter. Excessive λ can shrink meaningful within-section variation.

**Research.** Domain augmentation varies nuisance conditions in source training. Distribution alignment encourages domain representations to have similar moments or geometry. Domain-adversarial training tries to remove domain-identifying information using an auxiliary adversary. Multi-domain training improves coverage if source groups span relevant shifts. These are possible methods, while the repository evidences section balancing and centre compactness as components. Compare ordinary sampling, balancing only, compactness only and the pair under the same budget and evaluation plan. [R1, R5, R11]

## Chapter 19 · Combining noise robustness and domain generalisation

**Intuition.** Adding background chatter can teach the model to ignore chatter. It cannot by itself reproduce a changed flow regime or microphone transfer function. Balancing source groups may help coverage while leaving the method sensitive to strong additive interference. Combining interventions requires measuring each contribution.

**Engineering.** A prospective factorial design could hold the frontend, base model, scoring and compute fixed with four arms: neither intervention, augmentation only, DG only and both. Build the first comparison around the adopted B5 protocol. Add Model P only under its own approved design. Cross clean/source noise with source/target domains only when the final-data stage permits it.

$$
I=M_{11}-M_{10}-M_{01}+M_{00}
$$

**Mathematics.** I is the interaction on a chosen endpoint scale; indexes 1 and 0 denote presence and absence of augmentation then DG. If AUCs are 0.68, 0.64, 0.63 and 0.60 respectively, I = 0.01. It is the additional joint effect beyond summing individual changes on that metric. The example assumes common observations and aligned score orientation. AUC is bounded and a difference on its scale need not transfer to the alert rule.

**Research.** Compare per-condition and per-section differences before aggregating so that heterogeneous effects stay visible. Preserve both seeds and paired recordings, keep clean harm visible, and record any FPR drift. Co-primary AUC and pAUC answer related questions and both can change in opposite directions. The current approved research disposition is a descriptive matched-reference B5 panel with formal success unevaluated. Generalisation, adaptation and combined augmentation-plus-DG await separate evidence. [R1, R10, R11]

# Part VI · Evaluation and statistics

## Chapter 20 · Anomaly scores and thresholds

**Intuition.** The score orders observations by unusualness. The threshold decides when to raise an alert. You can move the threshold without changing the underlying rank. A detector with good rank can still make too many alerts if the score range shifts in service.

Figure 6. Recording score and threshold fit.

```mermaid
flowchart LR
  A["Five window anomaly scores"] --> B["Recording mean"]
  B --> C["Compare score with threshold"]
  D["Clean calibration normal scores"] --> E["Conservative normal-FPR fit"]
  E --> C
```

**Engineering.** `score_known_sections` computes B5 window scores. `aggregate_recording_scores` groups by recording and enforces capacity and membership checks for the configured five windows. `fit_conservative_normal_threshold` in `src/argus/evaluation/metrics.py` takes eligible normal `ScoreRecord` values, finds a conservative threshold within an empirical FPR cap, and returns its threshold and fit evidence. The comparison uses ≥. The common threshold in the prospective B5 study is per trained arm/seed, based on its clean normal calibration scores. Per-machine thresholds would require enough permissible normal calibration support for each machine and an explicit pooling/fallback rule. [R5, R10]

**Worked threshold.** A cap of 0.10 on 60 calibration normals allows at most six flagged calibration scores. With unique values the lowest allowed cut-off is the sixth-largest score. If ties at that candidate would flag seven observations, the implementation moves to the next feasible threshold and can go just above the observed maximum. This fit controls the observed calibration count. The detection rate and FPR on a separate panel can still differ.

$$
z=\frac{s-\mu}{\sigma},\qquad r=\frac{s-m}{Q_{75}-Q_{25}}
$$

**Mathematics.** s is the anomaly score, μ and σ are fit-reference mean and standard deviation, m is its median, and Q₇₅ − Q₂₅ is its interquartile range. If s = 14, μ = 10 and σ = 2 then z = 2. If m = 11 and IQR = 4 then r = 0.75. These transformations require positive scales or an explicit zero-scale fallback. Strictly increasing score transformations preserve rankings within a section. Applying different transforms by section can change pooled ranks. Use the same scoring rule during threshold fit and scoring. Per-section scaling can shift who crosses a common threshold.

**Code reading.** The following reducer excerpt accepts a sequence of window scores and returns the configured summary. Mean dampens single-window spikes, while max can amplify them and respond to isolated noise. Test the same five scores under each rule, including a single spike, all ties and invalid counts at the recording level. [R8]

```python
def reduce_window_scores(
    window_scores: Sequence[float] | np.ndarray,
    method: str = "mean",
) -> float:
    """Reduce a 1D sequence of finite window anomaly scores into a recording score."""
    if method not in SUPPORTED_AGGREGATION_METHODS:
        raise ValueError(
            f"Unsupported temporal aggregation method {method!r}; "
            f"expected one of {SUPPORTED_AGGREGATION_METHODS}"
        )
    arr = np.asarray(window_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("window_scores must be a non-empty 1D array or sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("window_scores contains non-finite values")

    if method == "mean":
        return float(np.mean(arr, dtype=np.float64))
    if method == "max":
        return float(np.max(arr))
    if method == "top_2_mean":
    # Remaining branches omitted.
```

**Research.** Threshold fitting on the evaluation set leaks operating-point information. Reusing calibration normals to fit two stages makes threshold results on those rows in-sample. ADR-009 permits prospective score standardisation fit only on training-normal scores under an approved protocol. It reserves clean calibration normals for the threshold and retains `mean:none`. Historical calibration-fit diagnostics require that qualification. [R8, R10]

## Chapter 21 · Evaluation metrics

**Intuition.** Treat benchmark anomalies as positive. True positives (TP) are correctly flagged anomalies. False positives (FP) are flagged normals. True negatives (TN) are accepted normals. False negatives (FN) are missed anomalies. Accuracy can look high in rare-event monitoring while detecting none of the anomalies.

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\quad
\mathrm{Recall}=\frac{TP}{TP+FN},\quad
\mathrm{FPR}=\frac{FP}{FP+TN},\quad
F_1=\frac{2TP}{2TP+FP+FN}
$$

**Mathematics.** If TP = 8, FP = 2, TN = 88 and FN = 2, precision and recall are 0.8, FPR is 2/90 ≈ 0.0222 and F1 is 0.8. An always-normal detector on 99 normal and one anomalous recording gives 99% accuracy and zero recall. When a denominator is zero, state the reporting convention and check whether the endpoint is defined.

**Engineering.** The receiver operating characteristic (ROC) sweeps the threshold, plotting recall against FPR. ROC-AUC integrates this curve. Equivalently it is the chance an anomaly score exceeds a randomly drawn normal score, with half credit for ties, for the studied cohort. For anomalies [0.8, 0.3] and normals [0.7, 0.2], three of four cross-class pairs are ordered correctly, so AUC = 0.75.

$$
A_f=\int_0^f\mathrm{TPR}(u)\,du,\qquad
A_{\mathrm{std}}=\frac{1}{2}\left[1+\frac{A_f-f^2/2}{f-f^2/2}\right]
$$

Here f is maximum FPR, u is the horizontal axis, TPR is recall, and A_f is the raw area up to f. For f = 0.1, chance raw area is 0.005 and perfect raw area is 0.1. A raw area of 0.02 gives 0.5789 after the McClish-style standardisation used by `partial_roc_auc_binary`. It interpolates the ROC at the cut-off. A pAUC at 0.1 describes low-FPR ranking and does not guarantee the actual FPR of a frozen threshold.

Figure 7. Evaluation flow for a frozen detector.

```mermaid
flowchart LR
  A["One score per recording"] --> B["Partition by role and section"]
  B --> C["Ranked ROC and partial ROC"]
  B --> D["Frozen threshold decisions"]
  D --> E["Confusion counts and rates"]
```

**Research.** False alarms per hour measure alert episodes per monitored normal hour under a defined debounce policy. If three events arise during 10 hours of eligible normal monitoring, the observed rate is 0.3/h. A clip FPR does not directly convert to event rate when windows overlap or alerts persist. Measure event policy, recording exposure, pauses, and the known normal status of that exposure. Show section, domain and condition metric panels and distinguish pooled from equal-weight reporting. [R1, R6, R10]

## Chapter 22 · Statistical reliability

**Intuition.** A seed controls random choices during a run. Repeating a fit with new seeds shows sensitivity to initialisation and sampling order. The same evaluation recordings remain the same evidence, regardless of how many seeds score them. Mean performance can hide sign changes.

$$
\bar d=\frac{1}{n}\sum_i d_i,\qquad
s_d=\sqrt{\frac{1}{n-1}\sum_i(d_i-\bar d)^2}
$$

**Mathematics.** dᵢ is a paired treatment-minus-control result and n is the number being summarised. For {0.03, 0.00, −0.01}, the mean is about 0.0067 and sample SD about 0.0208. This spread is neither a population confidence interval nor an independent sample of machines. Effect size here is an absolute metric difference. A confidence interval describes sampling uncertainty under the procedure’s assumptions. A p-value under a specified null describes how extreme a test result is and does not give the probability that the hypothesis is true.

**Engineering.** A paired bootstrap resamples evaluation units with replacement and reuses the same sampled identities for both models. A stratified bootstrap does so within defined groups, such as section and label, to preserve support. `src/argus/evaluation/confidence_intervals.py` and `baseline_uncertainty.py` support historical saved-score comparisons. `paired_recording_resampling.py` and generated feasibility code explore keeping complete evaluation vectors together across conditions and arms. If known recordings share one session, the session is often the better resampling unit. Reused noise can introduce another dependence axis. Fail or document a sparse cell whose draw lacks either class. [R6, R10]

**Research.** Day 24 reports B5 minus B1 selection AUC +0.0344 with a historical paired 95% interval about [−0.0397, 0.1117]. This is compatible with a range of effects on the historical design. Selecting winners from many combinations and then using ordinary intervals on the same panel creates selection bias and multiplicity. Three seeds do not solve it. Label preregistered primary endpoints, record the candidate family, and fix the resampling unit and missing-cell policy before inference. Because mutual physical/session independence could not be established, the adopted first matched-reference report stays descriptive. [R6, R8, R10]

## Chapter 23 · Understanding our actual results

**Reading discipline.** The following panels transcribe saved development metrics and the inventory covers the tracked result archive. No new scoring or evaluation was executed for this handbook. Selection metrics can reflect tuning and repeated panel reuse. Labelled calibration-role diagnostics include the cohort whose normals supplied threshold fitting, so fixed-threshold outcomes on those normals are in-sample. The archived tables do not constitute target or independent field measurements. [R6–R10]

### 23.1 Source-development baselines

The saved aggregate rows each cover 60 normals and 60 anomalies per role. OCSVM fitted normal feature scalers and RBF models per section, then selected ν and γ on the selection role. The statistical controls used source-normal robust energy and six-feature diagonal distances. Shrinkage Mahalanobis fitted normal covariance over all 166 features. B3 reconstructed those features with a normal-only autoencoder. B5 learned a section-discriminative log-mel embedding from 13,500 source-normal windows and fitted section-normal covariance. All used a threshold defined from calibration normals under their respective historical recipe. [R5, R6]

| Archive and method | Selection AUC | Selection pAUC | Selection FPR | Selection recall | Calibration AUC / pAUC |
| --- | ---: | ---: | ---: | ---: | --- |
| Day 13 · RBF OCSVM | .5947 | .5819 | .0333 | .2333 | .5506 / .5249 |
| Day 15 · robust energy | .5181 | .5439 | .0667 | .1500 | .4858 / .5146 |
| Day 15 · six-feature diagonal | .6378 | .5702 | .1000 | .2667 | .4847 / .5351 |
| Day 16 · shrinkage Mahalanobis | .6306 | .5482 | .0833 | .1833 | .5936 / .5073 |
| Day 19 · dense AE | .6186 | .5102 | .0833 | .1500 | .5544 / .4927 |
| Day 23 · compact CNN B5 | .6292 | .5863 | .0667 | .2833 | .5611 / .5234 |

*Table 9. Historical pooled source-development baseline results from each named section_metrics.csv, overall rows. pAUC is standardised at maximum FPR 0.1. [R6]*

**A · Saved observations.** B5 ranked similarly to the shrinkage baseline by pooled AUC. The OCSVM flagged only two normals but detected 14 of 60 anomalies. B5 flagged four normals and detected 17. The six-feature method scored higher in selection AUC but was near chance in calibration AUC. These reversals justify strong simple comparators and section diagnostics. Day 17 intervals did not establish a stable primary advantage over OCSVM. Day 20 B3-minus-OCSVM selection pAUC difference was −0.0716, with archived interval [−0.1316, −0.0015], under that historical comparison. Day 24 reported wide B5 comparisons and concentrated miss patterns. The residual and error files do not establish physical causes.

**Reproducibility and viva use.** Day 14 documents a clean local replay of early pipeline evidence in the implementer’s environment, including stable Day 12 score bytes. This is scoped evidence and not independent team reproduction. Use Table 9 as development observations. Explain why the method-specific trade-offs and the reused panel prevent a claim that B5 wins. The later neural experiments have saved reports and configurations. Their independent reproduction is not established by this handbook. [R6, R9]

### 23.2 Day 37 noise comparison

**B · Historical real-audio result with a reference-policy confound.** The two B5 arms used the same source training cohort, three seeds, 12 epochs and a shared normaliser. The treatment mixed DEMAND with full source parents at probability 0.5 and discrete SNRs. The control fitted a clean embedding reference while the treatment fitted a deterministic augmented embedding reference. Both fitted thresholds on clean calibration normals. Evaluation covered two source-development roles and five conditions with a held-out DEMAND archive group. Holding out the noise archives does not turn the pump recordings into a target domain. The numerical differences compare whole pipelines with both factors, so they do not isolate training augmentation. [R7, R9, R10]

| Seed | Control clean AUC / pAUC | Treatment clean AUC / pAUC | Δ AUC | Δ pAUC |
| --- | --- | --- | ---: | ---: |
| 22082026 | .6292 / .5863 | .6589 / .5453 | +.0297 | −.0410 |
| 22082027 | .6347 / .5804 | .6353 / .5716 | +.0006 | −.0088 |
| 22082028 | .6558 / .5819 | .6486 / .5731 | −.0072 | −.0088 |
| Published mean | .6399 / .5828 | .6476 / .5634 | +.0077 | −.0194 |

*Table 10. Day 37 clean, pooled source-selection metrics, 120 recordings per seed and arm. Values and differences rounded from saved metrics. [R7]*

Figure 8. Day 37 paired pooled source-selection ROC-AUC differences by condition and seed. Positive differences favour the historical treatment pipeline. The figure plots the archived metric rows.

<!-- chart: day37 -->
```csv
Condition,Seed,Control ROC-AUC,Treatment ROC-AUC
Clean,22082026,0.6291666667,0.6588888889
Clean,22082027,0.6347222222,0.6352777778
Clean,22082028,0.6558333333,0.6486111111
+12 dB,22082026,0.6330555556,0.6452777778
+12 dB,22082027,0.6569444444,0.6344444444
+12 dB,22082028,0.6552777778,0.6469444444
+6 dB,22082026,0.6491666667,0.6697222222
+6 dB,22082027,0.6572222222,0.6488888889
+6 dB,22082028,0.6519444444,0.6352777778
0 dB,22082026,0.5666666667,0.6486111111
0 dB,22082027,0.6380555556,0.6277777778
0 dB,22082028,0.6113888889,0.6175000000
−6 dB,22082026,0.5480555556,0.6108333333
−6 dB,22082027,0.6052777778,0.6138888889
−6 dB,22082028,0.5138888889,0.5800000000
```

On clean selection, mean FPR increased from .0944 to .1278. The three AUC differences have mixed signs, and pAUC decreases for each seed. In the noisy cells the effect varies across SNR and seed; the archived noise-sign qualification governs interpretation of the old narrative. FYP-I can present this as motivation for disentangling treatment and reference policy. It cannot present a robust improvement, an independent experiment reproduction or a target result. [R7, R9]

### 23.3 Temporal aggregation, B4 and later B5 exports

| Evidence | What was actually tested or saved | Maturity and FYP-I wording |
| --- | --- | --- |
| Day 39 | B5 Days 37 recording means across 3 seeds, 2 arms, 5 conditions, selection/calibration and per-section/pooled panels. One canonical mean/none cell; two historical calibration-fit mean diagnostics. Fifteen non-mean cells lacked windows and two train-fit mean cells lacked train scores. | **B.** Early ablation was input-limited. Report weak Section 02 diagnostics and opposing ranking/threshold effects with qualifications. |
| Day 40 B4 | Two frozen compact random-initialised encoders. The per-method selection AUC/pAUC are .4486/.5029 for YAMNet-topology and .5600/.5424 for PANNs-topology. Calibration pairs are .4847/.5029 and .5639/.4912. | **A** as archived random controls. **B** for producing-code replay and genuine pretrained transfer. Read the method-specific rows. The original comparison summary duplicated PANNs; a later separate method-aware repair corrected attribution. |
| Day 40 window grid | B1-labelled shrinkage Mahalanobis, B3 and both B4 controls. The development table has 960 rows and the train table 10,800, with zero B5 rows. Grid has 336 metric cells including 56 duplicate none-fit-role cells. | **B.** Historical selection and calibration diagnostics. The implemented grid differed from the 3 × 5 × 2 registry plan. Use the correction note. |
| Separate B5 export | 7,200 development and 16,200 train-normal recording rows carrying five window values per row. The receipt verifies zero maximum discrepancy between exported-window means and the saved recording values. | **A** for saved window evidence and derived receipt re-verification. **B** for producing-code provenance and neural-model replay. This export did not alter Day 40. |
| Separate B5 scoring ablation | 6,000 metric cells, 250 summaries and 36 bootstrap rows; 25 distinct candidates per arm/condition, with historical calibration fit variants. | **B.** Retained mean/none by ADR-009. Present as an exploratory study with a reporting defect and limited inference. |

*Table 11. Temporal and B4/B5 evidence chronology. [R8, R9]*

The present B5 scoring script’s Markdown Section 02 report groups rows by `(split_role, aggregation_method, standardization_mode)`. It retains role and discards arm and standardiser fit-role identities. It consequently pools across both arms and across multiple fit roles for standardised cells. The main metrics still carry those identities, and the decision contract uses same-arm, same-condition complete distinct-seed evidence. The Markdown table’s clean mean/none AUC .6546 for selection and .4050 for calibration are mixed-arm summaries. A monotonic transform cannot repair within-section inversion. The archive emphasises Section 02 as a failure case without proving why it occurs. Prospective use of calibration normals for standardisation is barred by ADR-009. [R8, R9]

```python
    section02: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in metric_rows:
        if row["evaluation_condition"] != "clean" or row["section"] != "02":
            continue
        section02[(row["split_role"], row["aggregation_method"], row["standardization_mode"])].append(
            float(row["roc_auc"])
        )
```

**Code reading.** The input is keyed metric rows and the output is an aggregated Markdown table. The missing identifiers are visible in the tuple appended to `section02`. A generated test with unequal arm/fit values should confirm that a report either retains those dimensions or labels its averaging explicitly. A report bug and a decision-contract repair have different implications for experimental evidence. [R8, R9]

### 23.4 Evidence inventory and remaining verification

The evidence inventory covers 91 tracked result artifacts at the anchor. The archive contains 53 CSVs, 28 JSON files, 5 SVGs, 4 Markdown files and 1 TOML file. The handbook chart uses saved CSV metrics. This inspection checks archived structure and scope without re-running builders. The local XML parser reported invalid markup in `results/experiments/day39_temporal_aggregation_v1/per_section_performance.svg`. Use its associated CSV and report for numerical evidence.

| Tracked artifact family | Question and answer | What can be defended |
| --- | --- | --- |
| Day 12–13 B1 development and report | Can the classical pipeline choose a kernel and produce development scores? Saved outputs and Day 14 receipt cover the early builder. | A scoped clean replay and weak development performance. |
| Day 15–17 statistical comparisons | Is the baseline stronger than cheap energy, diagonal or shrinkage controls? Saved point estimates and paired metrics are mixed. | Baseline sensitivity and uncertainty on the reused panel. |
| Day 18, 21 and 22 checkpoints | Can the AE and CNN cores run deterministically, and does the cache match the frozen feature frontend? Generated cores and historical cache validation have separate receipts. | Implementation and cache parity at scoped anchors. |
| Day 19–20 B3 and diagnostic | Does a normal-only reconstruction score rank anomalies and why might it fail? Saved error records and residual-family reports supplement the metrics. | Weak low-FPR ranking and descriptive residual patterns. |
| Day 23–24 B5 and diagnostic | Does one fixed CNN seed improve ranking or operating behaviour? Saved section, interval and failure reports show mixed performance. | Conditional baseline trade-offs and weak sections. |
| Day 25, 30 and 31 checkpoints | Do controlled SNR, parent-safe selection and the paired workflow compose? Generated provenance and reports exercise the path. | Generated software checks only. |
| Day 37, Day 39, Day 40, B5 export and ablation | Train noise effect, recording reduction, random embedding controls and table provenance. See §§23.2–23.3. | Qualified development evidence, with historical design and replay gaps. |
| Standalone section-distribution diagnostic | Do score profiles differ across reviewed development sections? Saved diagnostic report and density illustration identify shifts. | Descriptive section differences without an identified physical cause. |
| November B5 input closures and paired fit | Are metadata, training noise and machine identity admissible within narrow scopes, and can a generated fit produce a frozen state? Committed closures and generated fixture code attest distinct stages. | Verified scoped progression. No launched real matched-reference run or reserved-waveform score is evidenced. |

*Table 12. Saved-result inventory by study. Saved score, bootstrap, error, provenance and report files are grouped with their producing study. [R6–R10]*

### 23.5 Current governance compared with the historical anchor

**A · Current at fe9262d.** `e9d0194` is a November 8 historical checkpoint. Gate 0 remains unpassed and the real-experiment query budget is zero. The separate operational grants were finite. The November 19 initial metadata attempt was sealed after its one attempt. The November 25 v2 attempt failed and was sealed. On November 27 v3 admitted two metadata packages, then machine waveform verification recorded 2,880 parents and 14,400 bounds, and training-noise verification recorded 160 parents across 10 archives. Each grant is spent and closed. Reserved noise was compared by declared identities and hashes only in the training-noise batch. Later commitments to the descriptive design and a generated fit runner do not renew a grant. [R9, R10]

**B/C · Remaining.** The November 7 reconciliation template still needs attributable acceptance of the gate authority/crosswalk, preservation and historical-replay disposition, scoped repair acceptance, protocol binding and query/stop-go decisions. Later D3 work supplies technical repair evidence. D4/D5 choices and the November 18 amendment settle specific design elements, not global gate passage. The specific next fit scope would bind the approved readers, exact inputs, destination, budget and producing code/environment. Reserved evaluation audio requires separate authority and a real verified freeze. Independent physical/session grouping and an inferential procedure remain unavailable for the first comparison. Historical registry wording, Day 40 anchor and score fit-role practice cannot be retroactively aligned with a later protocol. [R9–R11]

# Part VII · Edge AI and embedded systems

## Chapter 24 · Model compression

**Intuition.** An edge device has limited memory and compute. You can represent a trained weight with fewer bits, remove unused computation or design a smaller model. Quantisation maps many nearby values to one stored level. Weak score separations can change order when rounded representations differ slightly.

| Format or technique | Main effect | Verification needed |
| --- | --- | --- |
| FP32 | Four bytes per weight before container overhead | Baseline numeric and task reference |
| FP16 | Two bytes per weight, narrower precision and range | Supported kernels and score/threshold drift |
| INT8 | One byte per quantised weight plus scales and metadata | Integer kernel coverage, artifact size, latency and metrics |
| Dynamic PTQ | Quantises some values using runtime activation scales | Calibration behaviour and runtime cost |
| Static PTQ | Uses fixed activation ranges from permissible representative inputs | Saturation, operator coverage and representative-data contract |
| Quantisation-aware training | Simulates quantisation effects during optimisation | Controlled retraining and separate frozen evaluation |

*Table 13. Compression choices and the evidence they require.*

$$
q=\mathrm{clip}\bigl(\mathrm{round}(x/a)+b,\,q_{\min},q_{\max}\bigr),
\qquad \hat{x}=a(q-b)
$$

**Mathematics.** x is a real value, q is its integer code, a is a positive scale and b is a zero point. For x = 0.47, a = 0.05 and b = 0, q = 9 and x̂ = 0.45, assuming the code is in range. Away from saturation the absolute rounding error is at most half a step. Per-channel scales can preserve details where one channel has lower amplitude than another. Repeated operations and a high-precision covariance distance can amplify embedding errors.

**Engineering.** `fold_batch_norm_into_conv` in `src/argus/edge/quantization_parity.py` folds inference-time BatchNorm into compatible convolutions. If the normalisation scale is 2 and the fixed offset is −1, a convolution output 3 becomes 5. The folded weights and bias can implement the same affine transformation. `quantize_encoder_int8_in_memory` rounds and dequantises into floating-point computation. `evaluate_fp32_int8_parity` reports synthetic checks such as embedding alignment, error, metric drift on synthetic labels where supplied and estimated weight footprint. The traced object is folded FP32. An export-fallback flag in profiling can be misleading, so verify the actual export engine and operator graph. [R9, R12]

**Research.** Compare the same windows through original FP32, portable FP32 and true INT8 runtime. Inspect embedding and score differences, tied ranks, decisions near threshold, absolute pAUC drift and falls in per-section performance. Freeze or explicitly justify calibration policy before comparing. Verify real kernel execution and performance on the device. No permitted real-audio exported-INT8 parity evidence was found at the anchor. [R1, R9, R12]

## Chapter 25 · Edge computing

**Intuition.** Cloud inference sends data or features to a remote service. Edge inference decides locally. A pump monitor can flag unusual audio during a network outage and send metadata when a connection is restored. The trade is strict local compute, memory and power limits.

| Concern | Local edge | Remote inference |
| --- | --- | --- |
| Latency | Capture, buffering, preprocessing, inference and aggregation | Local capture and upload plus network/service delay |
| Reliability | Can make decisions offline using a frozen local model | Requires capacity and connectivity for live decisions |
| Resource budget | Device RAM, CPU, storage, power and thermal limits | Service costs, throughput and traffic |
| Data flow | Send versioned events by default | More raw signals or features may leave the device |
| Updates | Controlled version rollout and rollback at each device | Central release with server/client compatibility |

*Table 14. Edge and cloud inference trade-offs.*

**Engineering.** Raspberry Pi-class boards can run Linux and standard runtimes. A microcontroller may have a fixed tensor arena and little flash. Choose a CPU by supported operators, available RAM and whole-pipeline timing. `profile_candidate_architecture` in `src/argus/edge/profiling.py` uses a synthetic tensor to estimate parameters, attention to operator support, MACs and activation footprint. The configured microcontroller gate, not a board measurement, uses 100,000 parameters, 128 KiB INT8 flash, 256 KiB peak activation budget and 50 million MACs. Day 40 reports failed limits for the studied B4 topologies. [R8, R9, R12]

**Mathematics.** Throughput is windows finished per second. Latency is time from input to output. A hypothetical 0.35 s preprocessing-plus-inference time for a 2 s window gives real-time factor 0.175, but ten-second aggregation delays the first complete recording score. At a 100 ms hop, 0.35 s per window would build a backlog on one serial worker. Report latency percentiles, not just the mean. Peak resident RAM includes tensors, model state, runtime and buffers.

**Research.** Performance measured on a laptop cannot certify a Pi or MCU. Measure p50/p95/p99 timing, total memory, CPU, power where measured, dropped input and long-run thermal throttling on a named board with named versions. Record whether initialization and warm-up are in scope. The project has estimates and synthetic checks for architecture planning. No physical benchmark or PC-to-device speed result has been established. [R1, R9, R12]

## Chapter 26 · Microphone integration

**Intuition.** A microphone’s placement changes what it hears. Moving closer can improve the pump-to-background ratio yet capture more vibration or overload the input. Document the geometry and gain, fix them while comparing algorithms, and track when they change.

**Engineering.** The proposed capture callback writes PCM chunks into a bounded ring buffer and timestamps them. A reader assembles full frames and complete model windows. Use a stable sample clock, track buffer overruns and preserve a gap marker. Keep model and network work away from the audio callback. A test fixture can simulate expected stereo input, sample-rate mismatch or disconnect while the approved benchmark decoder continues to require exact-rate mono. Capture settings and preprocessing versions must accompany an event record.

**Mathematics.** At 16,000 samples/s, 16-bit mono generates 32,000 bytes/s of PCM. Two seconds require 64,000 bytes before overhead and ten seconds require 320,000 bytes. A 20 ms chunk has 320 samples. With a two-second window and one-second hop, one score is produced every second after the initial window fills. The shared half makes adjacent windows dependent and double-counts some observed time if counted as independent.

**Research.** Design safe tests around normal operation: record fixed geometry across repeat sessions with approved access, log load and nearby sound, and quantify dropouts and false alarms. Benchmarked positives and field normal sessions answer different questions. Report duration and session grouping. No purchase, microphone integration or on-device capture evidence was identified in the inspected project sources. The PSD defers major purchases to Gate 4 and prefers borrowing. [R1, R9, I1–I3]

## Chapter 27 · Edge deployment plan

Figure 9. Proposed edge inference and event delivery.

```mermaid
flowchart LR
  A["Microphone + capture buffer"] --> B["Versioned windows + log-mel"]
  B --> C["Frozen encoder + section reference"]
  C --> D["Recording score + decision"]
  D --> E["Event queue + local alert"]
```

**Intuition.** The offline pipeline begins with audited files. A live system must assemble its own reliable samples in order. It also needs to indicate missing data so a stopped microphone cannot silently appear normal.

**Engineering.** A proposed capture worker produces the same meaningful window tensor as the reference implementation. A frozen encoder yields embeddings, a section reference yields distances and mean aggregation yields the recording score. A decision module applies the calibrated threshold, then a debounce policy groups persistent detections into alerts. Event delivery retries through a bounded local queue with stable event IDs. Export promotion needs a signed-off version binding the frontend, model, references and threshold. Current Argus has core feature/model/scoring functions and synthetic parity. Capture, portable production runtime and event delivery are planned. [R1, R4, R5, R10, R12]

**Mathematics.** A deployed score computed once per disjoint ten-second interval would yield at most 360 clip decisions per hour. A hypothetical 1% independent clip FPR implies an average 3.6 clip flags per hour if every interval is healthy. A real alert rate depends on overlapping intervals, temporal dependence, reset and debounce.

**Research.** After a laptop MVP and authorized export comparison, measure on the target board. Define a dropped-window limit, soak run, false-alarm protocol and version rollback scenario. Compare the offline and streaming implementations on identical permitted data before deploying. Unknown section identity needs an approved fallback or an explicit unsupported state. Guessing a section can arbitrarily move the distance.

# Part VIII · Software system engineering

## Chapter 28 · System architecture

Figure 10. Implemented research system and planned product integration.

```mermaid
flowchart TD
  A["Research: governed data + frontend"] --> B["Research: fit, score, evaluate"]
  B --> C["Frozen model and scoring contract"]
  C --> D["Planned edge microphone runtime"]
  D --> E["Planned FastAPI ingestion"]
  E --> F["Planned database"]
  F --> G["Planned dashboard"]
```

**Intuition.** The research path discovers whether a method works. The delivery path uses a fixed method and provides operators with an event history and system-health feedback. Putting both on the same diagram makes the handoff explicit.

**Engineering.** The handoff should pin sample rate, axes, normaliser, encoder, reference state, threshold and version. The paired fit implementation takes an admitted catalog plus caller-authorised buffer readers, checks declared disjointness before intake, reads only training normals, calibration normals and training noise for the fit stage, and verifies WAV identity and bounds. `run_paired_fit` writes six encoder/reference/threshold bundles and three per-seed augmentation lineage outputs, then atomically publishes the freeze. `verify_paired_freeze` verifies expected binding, digests, arm/seed coverage and states. Selection and reserved evaluation noise are declarations in that work stage. [R10]

**Mathematics.** Treat the six states as the Cartesian product of three seeds and two arms. If one file is missing, only five of the six required states exist. Publishing an atomic success record after coverage checks prevents a downstream evaluator from mistaking an incomplete batch for an official frozen comparison.

**Research.** The model bundle is part of a scientific method, while API event contracts are software architecture. An event stream can work independently of scientific accuracy. Verify the evidence chain separately from the event and retry path. Today the current code verifies generated fit flows. A production edge capture, backend and dashboard are PSD design items. [R1, R10, R12]

## Chapter 29 · Python project structure

| Entry point or directory | Inputs and dependencies | Outputs and consumers |
| --- | --- | --- |
| `configs/` | Versioned TOML/JSON, archive digests and role bindings | Parameters for CLIs and provenance receipts |
| `scripts/` | CLI flags, loader contracts and specified repository paths | Manifest, feature, report, review or model pipeline launch |
| `src/argus/data/` | Audited archives, naming rules, hashes and split config | Manifest identities, role assignments and leakage checks |
| `src/argus/audio/` and `features/` | Audited PCM, approved noise, framing and DSP parameters | Float windows, augmentation provenance, log-mel and handcrafted matrices |
| `src/argus/models/` | Features, flags or supplied approved buffers | Fitted sections, embeddings, window scores and frozen state bundles |
| `src/argus/evaluation/` | Identity-bound scores, thresholds, labels in permitted roles | Metrics, confidence tools, aggregation or diagnostics |
| `src/argus/governance/` | Scope and hash bindings, admission decisions, repository state | Rejections, immutable receipts and bounded consumption |
| `src/argus/edge/` | Candidates and generated tensors for inspected checks | Analytical resource estimates and synthetic parity evidence |
| `results/` and `outputs/` | Their producing builders | Tracked research reports/scores versus ignored runtime and private artifacts |
| `tests/`, `docs/`, `presentation/` | Fixtures, project decisions, seminar content | Regression coverage, research contract and academic material |

*Table 15. Repository tour with data flow. [R1, R3–R12]*

**Intuition.** A CLI provides a reproducible doorway. Shared package code holds invariants, while configurations name the particular approved run. When an examiner asks “where does that happen?” start from the CLI and follow the first substantive function.

**Engineering.** `scripts/run_ocsvm_baseline.py` enters the OCSVM development controller. `scripts/build_logmel_cache.py` calls the cache builder, which relies on waveform and leakage modules. `scripts/review_b5_paired_fit.py` checks source and closure bindings without opening runtime outputs. Read the model configuration and the paired protocol before opening a runner. `pyproject.toml` registers a src-layout package; NumPy, SciPy, scikit-learn and PyTorch implement most DSP/ML operations. Reproducibility uses pinned dependencies and independently identifiable source.

**Mathematics and research.** Each boundary should preserve units, shape and order. Handcrafted B1 has one vector per window and B5 a time-by-mel matrix. Swapping axes can preserve the element count 198 × 64 = 12,672 and still change what each filter sees. Factor reusable core functions away from runners so fixtures can check the transform without authorising a full experiment. For an empirical claim find the report, config and producing identity together. [R4–R12]

## Chapter 30 · FastAPI backend

**Intuition.** An application programming interface defines how one program talks to another. HTTP carries a request and response. A REST-style route identifies a resource and uses standard methods such as POST to submit data or GET to retrieve it. JSON is a structured text representation. Pydantic can validate types and constraints before unsafe or inconsistent values reach storage.

Figure 11. Planned backend boundary.

```mermaid
flowchart LR
  A["Edge sends versioned event"] --> B["FastAPI request validation"]
  B --> C["Durable event insert"]
  C --> D["Query API"]
  D --> E["Dashboard trends and alerts"]
```

**Engineering.** The PSD calls for versioned event ingestion, queries and device health. Example planned endpoints could accept events and expose recent history. Validation would require a device and machine identity, UTC recording time, finite score, threshold and model version. A post with an inconsistent version or invalid payload should return a documented client error. A duplicate event should be idempotent, meaning repeating the request preserves the same logical outcome. A transient service failure should leave the device queue available for bounded retry. These are proposed contracts. No FastAPI app, inference endpoint, migration or deployed backend was found in the inspected source and packaging. [R1, R9]

**Mathematics.** Deduplicate with a unique event key scoped to device or deployment, for example (device, event). If one device retries a submission three times, storage should still contain one logical event. An inference endpoint would need an explicit sample format or feature schema and compatible version. The intended edge-first design computes the score locally and submits the event.

**Research.** A working endpoint can demonstrate reliable transport, and controlled evaluation establishes detection behaviour. Test both boundaries. Simulate malformed JSON, incompatible versions, duplicate IDs and server outage. Verify no anomaly claim depends on network availability or retrieval success.

## Chapter 31 · Database and dashboard

**Intuition.** A warning displayed once is difficult to review. A database can preserve when, where and under which method an event occurred. A dashboard can show score trajectories, threshold changes and device health so an operator can inspect the context.

**Engineering.** The planned records include machine/device identity and configuration, model version, raw score and threshold, recording/received time, operational status and alert episode data. Index machine ID and timestamp for history queries. Store the frontend/version boundary, units and conditions so thresholds from different releases are interpretable. Define retention and avoid retaining raw audio by default unless policy and scope permit it. The dashboard should expose status, recent alerts, a score line with threshold, and offline/stale-device indicators. It should preserve the distinction between unusual sound and missing data. [R1]

**Mathematics.** Over a gap-free hour, one status entry per ten-second interval is 360 rows per machine. With five machines that is 1,800/hour under this illustrative schedule. Multiplying the row and index footprint by retention hours gives a first storage estimate. Alert-only delivery generates fewer rows but sacrifices the continuous baseline and requires separate heartbeat data.

**Research.** Sensor drift can produce persistent alerts while the detector is running correctly against its old assumptions. Show the score with its version and audit calibration changes. A dashboard view should communicate evidence for inspection instead of implying fault labels. The data model and dashboard remain specified engineering work. No operational persistence or alert UI was found. [R1, R9]

## Chapter 32 · Integration and testing

| Check | Evidence produced | Example |
| --- | --- | --- |
| Unit test | A focused function or invariant under controlled inputs | Invalid lineage rejected by the leakage guard |
| Integration test | Shared contracts behave together | Generated WAVs reach paired training, parameter freeze and re-load checks |
| End-to-end system test | Whole deployed system handles a scenario | Planned audio callback → score → backend → stored event with retry |
| Empirical experiment | A measured result on a defined panel | Historical source-development comparison |
| Hardware measurement | Runtime and resource behaviour on a specified platform | Planned CPU timing, thermal soak and dropped-window monitoring |

*Table 16. Software correctness and experimental evidence answer different questions.*

**Intuition.** Check components with tiny examples whose expected output you can calculate. Then verify integration under realistic conditions and preserve evidence of every failure. A known-answer fixture and a field test solve different problems.

**Engineering.** The suite includes fixtures for bad roles, sample bounds, overlaps, thresholds, temporal aggregation, Model P components, quantisation simulation and repository policy. `tests/models/test_matched_reference_fit_runner.py` exercises six generated fits, verifies publication, and challenges tampering, missing bundles, wrong bindings and protected role use. The Day 40 producer guard tests verify failure before frozen-input access when commit or cleanliness checks fail. Prior test counts are tied to their own receipts and scope. There was no full-suite run for this handbook. [R5, R8–R12]

**Mathematics.** For known arrays, compare exact identity where required for byte receipts and use a documented absolute or relative tolerance for floating-point transforms. A mean error of zero can hide positive and negative deviations. Use max absolute error and finite-value checks when validating parity, then evaluate ranking and threshold changes.

**Research.** A passing unit test warrants the tested property under its fixture assumptions. Real-audio parity, independent reproduction and physical performance require their own permitted evidence. A code change can legitimately protective-gate a run while leaving a historical result untouched. In the thesis distinguish a reproduced derived receipt, a rerun of the original builder, and independent reproduction by someone else.

# Part IX · Research, project management and academic defence

## Chapter 33 · Literature review and research novelty

**Intuition.** A literature review compares questions and methods. For each paper identify what the authors knew during training, what changed at test, what the baseline was and how evidence was measured. Then ask which unresolved decision applies to Argus. A difference in dataset, input modality or test information limits a numerical comparison.

| Local or registry source | Method or finding from the source | Relevance and limit for Argus |
| --- | --- | --- |
| Purohit et al., MIMII [L1] | Industrial machine recordings and an autoencoder benchmark; discusses difficulties from noise and nonstationarity | Original MIMII is distinct from our DUE pump split. |
| Tanabe et al., MIMII DUE [L2] | Benchmark formed around operating and environmental shifts | Grounds our source/target question. Citation from the project registry. |
| Dohi et al., MIMII DG [L3] | Two detection systems showed target degradation | Motivation for unseen-condition evaluation. Dataset and support differ. |
| Koizumi et al., ToyADMOS [L4] | Miniature-machine anomaly benchmark | Illustrates benchmark design. Local machine work uses safe normal operation. |
| Wilkinghoff et al. [L5] | Reviews DA, DG, invariance, disentanglement and scoring | Supplies a taxonomy for Model P and adaptation branches. |
| Nishida et al., DCASE 2025/2026 [L6] | First-shot task and later two-channel noise-aware task | Two-channel acquisition is a separate scope. |
| Jombo and Zhang [L7] | Reviews non-contact monitoring and sensitivity to background and operating conditions | Supports the problem framing and sensor placement concerns. |
| Müller et al. [L8] | Image-transfer features on machine audio, including OCSVM and GMM scoring | Motivates a genuine pretrained comparator. B4 random controls cannot show transfer. |
| Wang and Liu [L9] | Dual-channel gated fusion, pretrained BEATs and AudioMAE, normal-reference scoring | Relevant alternative with different inputs, protocol and compute requirements. |

*Table 17. Paper-to-project comparison. Findings belong to the cited publications.*

**Engineering.** Record dataset, target information, representation, score, metric, compute and limitations for each paper. Cite the DUE registry for the benchmark and Dohi or Wilkinghoff for adaptation versus generalisation. Use the departmental IEEE style where the template requests it. [I3]

**Mathematics.** Compare the same estimand. A harmonic mean across several reported metrics and a pooled AUC summarise different things. For 0.5 and 0.8, the harmonic mean is about 0.615 and the arithmetic mean is 0.65. Pooling the underlying scores before ranking can produce a different answer again.

**Research.** Defensible novelty is a specific validated experimental or systems result with a clear baseline. The repository supports design intent and preliminary source observations. A controlled matched-reference study and resource-aware frozen comparison could establish project-specific evidence. Log-mel, Mahalanobis scoring, augmentation and pretrained transfer are established methods.

## Chapter 34 · Research contribution versus engineering contribution

**Intuition.** A running program demonstrates that components connect under specified conditions. A valid experiment asks a question with controls. A research contribution yields a finding others can evaluate and reproduce.

**Engineering.** The manifested data boundary, configurable DSP, source-normal baselines and paired fit/freeze code are software deliverables. A production dashboard and durable device alerts would add engineering value. A table showing a frozen model operating with verified INT8 kernels and retained ranking at lower device latency would add empirical systems evidence.

**Mathematics.** Distinguish an estimate from a decision criterion. With AUC difference +0.01 and a lower-bound-above-zero criterion, an interval [−0.03, +0.05] gives no formal pass. Lower cost needs a measured quantity, for example a latency change under a fixed workload and device. The adopted descriptive B5 study records point differences and leaves formal success unevaluated.

**Research.** Publication-quality evidence needs a documented sampling unit, fair comparisons, valid uncertainty or a descriptive estimand, credible baselines, complete result cells including losses and exact traceable artifacts. Stronger claims also need the final condition and device context. A well-documented negative result can make a defensible contribution. [R1, R9–R12]

## Chapter 35 · Project timeline and execution strategy

**A · Completed or available.** The foundation includes data/source governance, frontend validation and baseline development, a historical record of experiments and corrections, closed B5 input checks, and a generated-input paired fit runner. The submitted proposal records Group 04, three students and a hardware/software scope. The project progress form records weekly work and the preliminary nature of noise, DG and compression. Its signature fields do not establish approval. [R1, R6–R10, I1, I2]

**C · Project phases.** The controlling PSD plans August 2026 through May 2027. Use FYP-I to defend the proposal, evidence boundary, completed development and next methodology. FYP-II includes controlled execution after approval, architecture decisions, portable export, device validation, application, final evaluation and thesis hardening. The October-to-March engineering roadmap is a planning record. The PSD extends deployment validation and defence into April–May 2027. Assessment expectations need responsible institutional confirmation. [R1, R11, I1–I3]

| Role | Primary responsibility | Cross-review |
| --- | --- | --- |
| Data and evaluation | Manifest, role, lineage and metric protocol | Verify runner scope and evaluation design |
| Modelling and research | Baselines, pairing, configuration and experiment records | Review edge numeric parity |
| Edge and systems | Capture, export, runtime, API and measurements | Reproduce research artifacts independently where feasible |

*Table 18. Proposed allocation aligned to the PSD, pending formal role and assessment confirmation.*

**Blocked dependency order.** Record Gate 0 dispositions and separately bind a prospective fit scope. Verify the real freeze before authorised reserved-noise scoring. Report the descriptive comparison and decide what to investigate next. Freeze a candidate before export. Measure laptop feasibility and obtain local quotations before the PSD’s Gate 4 purchasing decision. Complete device testing and versioned acceptance before final authorisation under the PSD. Audit and PSD gate numbering differ and require a crosswalk. [R1, R9–R11]

**Budget arithmetic.** The preferred total is PKR 25,000–35,000 and the cap is 50,000. PSD envelopes are 15,000–22,000 for device and support hardware, 4,000–8,000 for microphone and mount, 2,000–5,000 for cables/storage and 3,000–8,000 for compute, printing or contingency. Upper values total 43,000. An illustrative 18,000 + 5,000 + 3,000 + 4,000 gives 30,000. Delay an SBC, accelerators and optional microphones until measured requirements and compatibility evidence justify them. Borrow where practical. [R1]

**Institutional material.** The completed form lists SDGs 9, 12 and 8 and complex engineering problem (CEP) characteristics including competing constraints and no obvious solution. It asks for TRC notification of supervisor, title or group changes. The seminar template requests introduction, literature and limitations, problem, objectives, SDG/CEP mapping, methodology, tools, outcomes, timeline and IEEE references. The progress form is a dated record and the nomination form records a nomination. These files supply no signed final experiment, independent reproduction or grading rubric. The frozen charter’s cover records an eight-month target and a PKR 32,000–35,000 recommendation. The later PSD controls the current planning horizon and budget. [I1–I3, R1]

## Chapter 36 · Limitations, risks and safety

**Intuition.** False alarms waste inspection time. Missed anomalies leave potentially important conditions unreported. An operator must be able to interpret the alarm within the equipment’s operating context.

**Engineering.** Track microphone movement and gain changes, missing timestamps, device dropout, calibration drift, out-of-support sections, clipping, corrupted files and stale releases. Include a separate state for missing or invalid audio. Report error cases and metric variation by section and domain. Preserve decisions and scope in records without retrofitting physical explanations for failures.

**Mathematics.** With illustrative prevalence 1%, recall 80% and FPR 5%, 10,000 clips yield about 80 true positives and 495 false positives in expectation. Precision is about 14%. This assumes the rates transfer and clips represent the monitored population. A balanced test with the same rates yields much higher precision.

**Research.** Verified physical/session independence is unavailable for the first matched-reference inference. The adopted panel is source-development and descriptive. Final target ranking, field event rate, compressed deployment and device capacity remain unverified. Local recordings should come from safely operated machinery with permission. The detector flags unusual acoustics and recommends inspection. Exact diagnosis, remaining useful life, prevention guarantees and certification require distinct evidence outside project scope. [R1, R3, R9–R12]

# Part X · FYP-I and viva mastery

## Chapter 37 · How to present PumpGuard Edge

**Thirty seconds.** Argus is our acoustic condition-monitoring FYP. It learns normal pump sounds and flags unusual acoustics for inspection. We have built a reproducible frontend and compared source-development baselines. The historical noise study was mixed, so the next comparison matches normal-reference policy across arms. Frozen-model export and measured edge trials are later milestones.

**Two minutes.** A healthy pump can sound unusual when a second machine starts. We use MIMII DUE pump to define a controlled benchmark and preserve recording identities, window bounds and data roles. Five two-second windows become log-mel matrices. The compact CNN learns section information from normal recordings, and distance to the section’s normal reference provides an anomaly score. We compare it with OCSVM, simple statistics, shrinkage distance and reconstruction. Day 23 B5 scored about .629 AUC and .586 partial AUC on source selection. Day 37’s mean clean AUC improved slightly while pAUC and false positives worsened. Reference policy differed between arms. The adopted follow-up uses the same panel, paired seeds and matched clean-reference policy. Gate 0 remains pending. Later we plan to test a frozen export, then device feasibility, FastAPI and monitoring.

### Five-minute speaking script

**Motivation.** Imagine that you monitor a healthy pump and a second machine nearby switches on. The pump has not changed, but the microphone has. We want a low-cost system to learn what normal machine operation sounds like and recommend inspection when the sound is unusual. It would assist an operator by giving them a place to look. Our research question is whether we can make that decision useful under new noise and operating conditions, then keep it useful after compressing the model for a low-cost device.

**Data and frontend.** We begin with the MIMII DUE pump benchmark because it contains source and shifted target conditions. We record provenance and assign each recording a role before making windows. Source training normals fit the model; labelled source development helps compare methods under approved scope; clean calibration normals set the operating threshold. The normal validation, adaptation and final test roles remain protected during development. A ten-second sample yields five two-second windows. For each window we compute short-time spectra, combine them into mel bands, and take the logarithm to get a compact time-by-frequency grid.

**Model and decision.** We compare classic methods and a learned encoder. One-Class SVM models a boundary in handcrafted features. An autoencoder tries to reconstruct those features. The compact CNN learns to distinguish sections using healthy examples. We take its embedding before the classifier and measure the distance to the appropriate section’s normal reference. The five distances yield a recording score. A separate normal calibration step decides how high that score must be to produce an unusual flag. ROC-AUC evaluates ranking, partial AUC focuses on low false-positive rates, and the threshold tells us how many normal clips are flagged and how many anomalies are caught.

**What the results say.** Our archived compact CNN selection AUC is about .629, with pAUC about .586. The statistical shrinkage baseline has about .631 AUC on that panel, so complexity has to justify itself in the next tests. In the initial three-seed experiment, reported average clean AUC rose by roughly eight thousandths, while pAUC fell by roughly two hundredths and false positives increased. The study also used an augmented normal reference for the treatment and a clean one for the control. We therefore cannot tell how much of the difference came from what the encoder saw during training. We present it as preliminary source-development evidence. Nothing in that comparison measures an untouched target.

**How we intend to finish.** The follow-up trains both arms using the same seed schedule and normalisation. Each encoder builds its own reference on the same clean training windows. Both arms receive the same realised evaluation mixtures. We plan to report full per-section and per-seed results, because we cannot establish independent session units for a stronger inference on this panel. The source implementation can freeze generated fits. Gate 0 and execution of this prospective comparison remain pending. After model selection we need to compare the portable and quantised runtimes on permitted audio, measure latency and memory on a named device, then integrate safe microphone capture and a simple alert history. The outcome we want to defend is whether our method performs acceptably under those specified conditions and what the device costs to run.

| Seminar segment | What to say and show |
| --- | --- |
| Title and introduction | Use the submitted Argus title. Describe an unusual acoustic cue and the inspection decision. |
| Literature and gap | Place MIMII, DUE and DG in context. Explain the value of a controlled augmentation-to-edge study. |
| Problem and objectives | Normal-only learning, source and target boundaries, reliable scoring and measured deployment. |
| SDGs and CEP | Explain SDGs 9, 12 and 8 as motivations, and the competing accuracy, compute and evidence constraints. |
| Methodology and tools | Trace manifest → WAV → log-mel → embedding → distance → score → threshold. |
| Preliminary results | Show source-development baselines and mixed paired results. State fit roles and reference confound. |
| Outcomes and timeline | Show prospective fit, authority and freeze dependencies before edge evaluation. |
| References and questions | Cite published benchmark and review sources. Name the anchor and locate the exact metric. |

*Table 19. FYP-I narrative aligned to the inspected seminar template. [I3]*

**Defence method.** Give the purpose, then the inputs and outputs, then the evidence boundary. With each number, name the metric, role, arm and fit information. If asked whether changing a threshold fixes low AUC, explain ranking versus the decision. If asked whether the first comparison demonstrates transfer, name the fixed source panel and the planned authorised target study.

## Chapter 38 · Difficult viva questions

### Audio and DSP

**1. Why can a microphone observe condition?** Moving parts and fluid dynamics affect pressure fluctuations. A microphone senses their acoustic consequences without contact. Room response, gain and interfering sources also contribute. *Follow-up:* Name a healthy cause of a changed spectrum, such as a different load.

**2. Why does phase matter?** Two coherent same-frequency components can reinforce or cancel depending on phase. Phase affects the waveform and what a microphone sees. *Follow-up:* Equal power spectra can hide different timing and phase.

**3. Why use 16 kHz?** It matches the audited benchmark and provides an 8 kHz Nyquist limit. Reducing it trades coverage for compute. *Follow-up:* With inadequate filtering a 10 kHz tone can appear at 6 kHz.

**4. Is PCM scaling fitted normalisation?** Dividing signed PCM integers by 32,768 changes the units deterministically. A standardiser learns mean and scale across permitted training observations.

**5. What does clipping destroy?** Saturation loses original amplitudes and introduces waveform distortion. It can add harmonics. Endpoint flags call for capture review and do not establish a specific physical cause.

**6. How do FFT and STFT differ?** An FFT computes the DFT for a vector. The STFT applies it repeatedly to framed and tapered signals. *Follow-up:* Zero extension makes the bin grid denser without increasing observation time.

**7. Why use Hann tapering?** Frames cut periodic waves at arbitrary phases. Tapering reduces discontinuities and sidelobes at the cost of broader main lobes and changed power normalisation.

**8. Where does 198 come from?** One window contains 32,000 samples. A 400-sample analysis frame advances by 160 without padding. There are 1 + floor((32,000 − 400)/160) complete frames, or 198.

**9. Why use mel bands?** Triangular filters reduce 513 FFT coordinates to 64 and retain denser sampling at low frequencies. B5 learns on this compact grid. A narrow cue can be smeared by coarse filters.

**10. Why take the log?** It compresses the power range. The floor avoids logging zero. Argus uses 10 log₁₀ for power with reference 1 and no top-dB clipping.

**11. What are MFCCs used for?** An orthonormal DCT-II compresses log-mel patterns. The classical vector uses 13 coefficients with mean and SD summaries. B5 consumes the full log-mel matrix.

**12. What are the two window scales?** The model window is two seconds, and the model hop is two seconds. Its STFT uses 25 ms frames every 10 ms. Overlap at the DSP scale creates no independent recordings.

### Data and validity

**13. Which benchmark did you use?** MIMII DUE pump, using the official DCASE 2021 development archive as transfer source. MIMII DG is a prospective benchmark. DUE’s target roles remain protected.

**14. What is a parent?** It is the source identity from which a window or noise crop descends. Preserve its ID, byte digest and sample bounds. Children of one parent share its lineage.

**15. Why don’t hashes prove independent machines?** Two files from one physical session can differ byte for byte. Hashes catch exact identity. Group by known machine/session lineage and report unknowns. *Follow-up:* Why can different files have the same physical group? A capture can be segmented, re-encoded or repeated without changing the underlying session.

**16. Why split before windowing?** Children carry cues from the same parent. Randomising children separately lets a model see the identity of its evaluation clips during training.

**17. Which data roles are protected?** Source normal validation, reserved target adaptation normals and both final splits. Configuration merely names those roles. Training, selection and calibration have separate permitted purposes.

**18. How do selection and calibration differ?** Selection compares policies on a prescribed labelled development cohort. Calibration fits an operating threshold from eligible clean normal scores. Calibration outcomes on the fit scores are in-sample. *Follow-up:* An apparent calibration FPR near 0.10 cannot show that a new normal panel meets the same cap.

**19. Why group DEMAND archives?** Channels and nearby crops can share a scene. Archive-level assignment prevents one declared archive from crossing training and reserved roles. Distinct archives do not alone establish independent environments.

**20. Why report source and target separately?** Easy source samples can hide target degradation in an aggregate. Report both at the frozen rule and show per-section support.

### Models and scoring

**21. How can B5 be normal-only and use cross-entropy?** Its class targets are section IDs on healthy training windows. The downstream anomaly model fits normal embedding references and measures departure from them.

**22. What do ν and γ do?** Under standard assumptions ν bounds the training outlier fraction above and support vector fraction below. γ controls RBF similarity decay with distance. Neither chooses the operational threshold directly. *Follow-up:* With γ near zero the RBF becomes almost constant, reducing discrimination.

**23. Why negate the OCSVM decision function?** Its default increases with normality. Negation aligns it with the common higher-is-more-unusual score direction.

**24. Why can an autoencoder reconstruct anomalies?** A smooth decoder may reconstruct observations near the normal manifold, and an expressive bottleneck can approach an identity. Evaluate score separation, especially at low FPR.

**25. What is depthwise-separable convolution?** Depthwise filters handle each input channel, then pointwise filters mix channels. This reduces weights versus a full spatial convolution. Speed depends on the actual kernel.

**26. What is the receptive field?** The input region capable of influencing one output. Stacked layers and stride typically expand it. Global average pooling combines locations and discards their exact position.

**27. Why follow a section classifier with distance?** The encoder learns section patterns without fault labels. The classifier predicts section identity, while distance asks whether acoustic features depart from healthy examples in a known section.

**28. Why shrink covariance?** Feature covariance can be poorly conditioned under correlation or limited support. Shrinkage blends it toward a simple target to stabilise the precision matrix. *Follow-up:* When does shrinkage fail to reflect normality? A single ellipsoid may still collapse several separate healthy modes.

**29. When is Euclidean adequate?** When scale is comparable and directions contribute similarly, a spherical geometry can work. Mahalanobis accounts for covariance. Cosine instead measures directional alignment.

**30. What pretrained evidence exists?** Archived Day 40 used deterministic frozen initialisation without checkpoint bindings. True transfer needs exact weights, supported architecture, validated loading, provenance and controlled comparison.

### Noise and domain generalisation

**31. What is −6 dB in the mixing formula?** Added noise RMS is nearly twice the recorded input’s RMS. The original waveform can already contain background. This is incremental mix SNR.

**32. Why mix before windowing?** A full-parent crop keeps interference continuous across adjacent windows, fixes one parent-level SNR and preserves traceable sample positions.

**33. What confounded Day 37?** The treatment changed training augmentation and reference fitting simultaneously. The prospective design changes augmentation while matching the clean data and reference policy across arms. *Follow-up:* A comparison that changes both weight training and scoring answers which complete pipeline did better on that panel.

**34. Why keep each arm’s own reference?** The two encoders define different embedding spaces. Sharing covariance values conflates them. Use each encoder’s embeddings from the same clean training windows.

**35. Does reserved noise make a new pump domain?** It changes the nuisance waveform on source pumps. Evaluating an unseen operating condition or physical environment is a separate study.

**36. How do DG and adaptation differ?** DG fits with source data and transfers frozen. Adaptation uses a separate, explicitly permitted target support set or statistics. Both require untouched evaluation data.

**37. What exists for Model P?** Source code and generated tests for section-balanced sampling and centre compactness. An integrated real-trained Model P with a controlled DG ablation remains unverified. *Follow-up:* Explain why section balance cannot by itself guarantee environment invariance.

**38. What can go wrong with centre loss?** Shrinking embeddings can suppress nuisance variation or erase useful variation. A section label need not identify an environmental domain. Compare sampling and loss separately.

**39. Did augmentation improve every seed?** Clean selection AUC changed by about +.0297, +.0006 and −.0072. Clean pAUC fell for all three. The differences apply to the confounded historical pipeline contrast.

**40. Why adopt a descriptive comparison?** The metadata could not establish independent physical/session units. The chosen summary reports complete paired fixed-panel effects while leaving formal success unevaluated.

### Metrics, statistics and governance

**41. Interpret AUC = 0.63.** On the panel an anomaly outranks a normal about 63% of the time, counting ties as half. AUC does not specify an alert threshold or predict event frequency.

**42. Why show pAUC at 0.1?** It measures ranking in the low-FPR region. State the cap and the standardisation convention. Here chance raw partial area 0.005 maps to 0.5.

**43. Can changing one threshold improve AUC?** It changes the operating point, not the underlying score ranks. A positive monotone transformation preserves within-section ranking. *Follow-up:* Section-specific monotone transforms can alter cross-section pooled ranks.

**44. Why isn’t FPR the false alarms per hour?** FPR is a fraction of evaluated normal units. Operational rates count alert episodes over normal monitored exposure. Overlap and debounce matter.

**45. How does Section 02 reporting obscure a weak cell?** The Markdown grouping key retains role while blending arms and some fit roles. Section-wise measurements in the full table retain these keys. A global pooled AUC also need not track within-section ranking.

**46. Where are the B5 window scores?** The Day 40 artifact contains none. A separate later B5 export stores five scores per row and a mean-parity receipt. The producing-neural-model replay remains an open question.

**47. What does an interval crossing zero mean?** Under its assumptions the procedure is compatible with effects of both signs. It does not establish equal methods. Explain the estimand and interval width. *Follow-up:* A wide interval is also compatible with operationally meaningful effects.

**48. Why pair the bootstrap?** Both arms scored the same units. Resample an identity once and reuse it in both score vectors. If records share a session, the independent unit can be larger.

**49. What distinguishes a protocol from a receipt?** A protocol defines permitted operations and decisions. A receipt records a scoped outcome and its identities. A registry row lists intent or status and needs supporting evidence.

**50. Did the November verifications pass Gate 0?** Scoped checks completed and closed their grants. Gate 0 remains unpassed, and the experiment budget is zero. AI self-review cannot substitute for independent or institutional acceptance.

### Edge, software and defence

**51. Is INT8 ready?** Generated tests round and dequantise values into floating computation. Real deployment requires a portable integer artifact, kernel evidence, real-audio parity and physical measurements. *Follow-up:* A graph or profiler should verify the effective integer operators rather than relying on a filename.

**52. Why fold batch normalisation?** Evaluation-mode statistics make it an affine mapping. A compatible convolution can absorb that scale and offset into weights and bias.

**53. Can high cosine parity hide score drift?** Yes. Magnitude and small differences along sensitive covariance directions can change scores or flip threshold decisions. Compare rankings and decisions in addition to embeddings.

**54. How would you select a board?** Measure the frozen workload, verify operators and driver support, then compare current quotes under the purchase gate. A target board name in a roadmap is an option.

**55. What contributes to streaming latency?** Acquisition, buffering, preprocessing, inference, recording aggregation, alert policy and delivery. Compute throughput must keep up with the window hop. *Follow-up:* The first recording-level result has a collection delay even if computation is instantaneous.

**56. What do you do with a dropped chunk?** Mark gaps and invalidate affected windows. Track device health and recovery. Filling with stale samples can conceal missing data.

**57. Why make events idempotent?** Network retries should still produce one logical row under a unique event key. A repeated key with conflicting data requires a defined conflict policy.

**58. What should a stored event contain?** Machine/device ID, time, versions, score, threshold, status and enough alert context to interpret the decision later. Persistence remains planned.

**59. What does a unit test prove?** A focused property under its assumptions and fixture inputs. Generated fits verify code contracts and error handling. Hardware performance and detection accuracy require separate evidence.

**60. Where is the novelty?** In a controlled and reproducible study across noise, transfer and edge cost, if the comparisons support it. The current achievement is implementation plus qualified development evidence. *Follow-up:* An answer of “we use a CNN” describes a model family rather than a research finding.

**61. What could fail during operation?** New healthy regimes can drift from the reference or noise can obscure a weak cue. State both false-alarm and missed-alert consequences. The alert recommends inspection.

**62. What can a reviewer verify today?** Source functions and policies, saved metric rows and closure records. Independent reproduction of principal findings needs separately authorised execution and a recorded non-author review.

## Chapter 39 · Explain our project like an engineer

### A. A normal pump recording enters the system

1. Bind the audited recording identity to its expected role and byte hash. Fail before deriving features if validation fails.
2. Decode exact-rate mono PCM, scale to float and take five disjoint two-second windows at the frozen sample bounds.
3. Frame, taper, transform, pool mel power and take logs. Apply B5’s training-derived per-band standardiser.
4. Compute embeddings and distances to the known section reference. Average the five scores.
5. If the resulting score is below threshold, issue no unusual flag. A high score on a healthy example is a benchmark false positive. **A** for offline scoring and **C** for operational alerting.

### B. An unusual recording enters the system

1. The anomaly label is not available during model fitting. An authorised labelled evaluation uses it after scoring.
2. The frontend stays fixed. A distinctive event can affect one window strongly and be diluted by the recording mean.
3. The frozen threshold determines the decision. A flagged anomaly is a true positive and a missed one a false negative.
4. A high score indicates a representation departure. Mechanical cause remains unknown. **A** for the development pattern.

### C. Background noise contaminates a healthy pump recording

1. In a controlled study verify the eligible recording and noise parent and crop, including archive role.
2. Calculate noise gain at the designated SNR. Mix the full parent before applying original window bounds.
3. Present both arms with the same realised evaluation mixture per paired cell.
4. Report ranking and threshold effects using fixed references and thresholds. **B** for historical causal inference. **C** for the planned real matched-reference result.

### D. A recording comes from an unseen environment

1. Freeze frontend, encoder, references and threshold at the end of approved development. The target remains protected until its authorised stage.
2. Score final target input without target fitting or retuning in the zero-shot protocol.
3. Report target and source separately under the same rule.
4. If performance degrades, record the failure. A separately governed adaptation branch can study permissible target support. **C** for authorised target evaluation.

### E. The model runs on an edge device

1. Capture timestamped PCM continuously and mark data gaps. Assemble complete windows.
2. Apply the frozen frontend and confirmed runtime artifact. Score relative to the pinned section reference.
3. Compare the aggregate with the threshold and create a local event if the alert policy triggers.
4. Queue event metadata under a stable ID and retry bounded delivery. Report stale capture separately.
5. Measure latency, RAM, dropped windows and thermal behaviour. **C** for the operational system. Synthetic profiling and parity software are **A** within their stated scope.

## Chapter 40 · What we know, what we do not know

**A · Verified current state.** Argus has a governed DUE pump benchmark, a configured waveform and log-mel frontend, reproducible early pipeline evidence and source-normal baselines with saved development measurements. B5 windows were exported later and verified at the saved-mean level. The paired runner implements generated fit/freeze checks. November closures establish scoped inputs and parent verification. Gate 0 is unpassed and the real-experiment budget is zero at the evidence anchor.

**B · Preliminary or unverified.** Day 37 shows a mixed whole-pipeline response and cannot isolate the augmentation effect. Day 40 B4 is a random-frozen control with corrected table attribution and unresolved historical replay. Scoring superiority, independent physical/session groups, genuine pretrained transfer, integrated Model P training, unseen-target performance, real-audio integer-runtime parity, physical edge performance and field false alarms remain unverified. Section 02 retains a Markdown reporting defect.

**C · Planned future work.** Record outstanding decisions and bind a real fit scope. Verify the six real states before separately approved reserved evaluation noise access. Complete the descriptive panel and settle whether inference and Model P are warranted. Freeze and export a candidate, measure real-audio parity and edge cost, implement capture, FastAPI, storage and monitoring, then complete authorised final evaluation and independent review.

**Student synthesis.** You should be able to follow a 160,000-sample parent into five feature matrices, explain what each model learns, calculate how ranking and threshold metrics differ, identify a design confound and trace a reported result to its role, scope and artifact. In viva describe which observation would change your conclusion.

# References

## Repository and research evidence

- **[R1] Scope and authority.** `AGENTS.md`; `README.md`; `docs/project_specification.md` (PSD v2.1, especially research hypotheses, evaluation, deployment, gates and budget); `docs/project_charter.md`; `docs/charter/Argus_Project_Charter_v1.0.pdf`; `docs/decision_log.md`; `docs/requirements_traceability_matrix.md`; `docs/definition_of_done.md`.
- **[R2] Provenance and licensing.** `docs/source_registry.md`; `THIRD_PARTY_DATA.md`; `docs/noise_source_registry.md`; `docs/acquisition_protocol.md`; `docs/audio_audit_protocol.md`; `docs/decisions/ADR-008-mimii-due-primary.md`; DUE official archive [Zenodo 4740355](https://zenodo.org/records/4740355), DCASE 2021 [Zenodo 4562016](https://zenodo.org/records/4562016), DEMAND [Zenodo 1227121](https://zenodo.org/records/1227121).
- **[R3] Roles and lineage.** `docs/data_card.md`; `docs/data_governance.md`; `docs/development_access_policy_v2.md`; `docs/split_protocol.md`; `docs/leakage_policy.md`; `docs/decisions/ADR-003-separate-dg-and-adaptation.md`; `configs/splits/mimii_due_pump_primary_v1.toml`; `configs/leakage/mimii_due_pump_development_v2.toml`; `src/argus/data/manifest.py`; `src/argus/data/split.py`; `src/argus/data/leakage.py`.
- **[R4] Waveform and DSP.** `src/argus/audio/waveform.py`; `src/argus/features/logmel.py`; `src/argus/features/logmel_cache.py`; `configs/preprocessing/mimii_due_pump_waveform_v1.toml`; `configs/preprocessing/mimii_due_pump_features_v1.toml`; `configs/preprocessing/day21_logmel_cache_v1.toml`; `results/checkpoints/day21_logmel_cache_v1/report.json`.
- **[R5] Baseline and Model P code.** `src/argus/models/ocsvm.py`; `statistical_sanity.py`, `mahalanobis.py`, `autoencoder.py`, `compact_cnn.py`, `domain_generalization.py` and corresponding development modules in the same directory; `configs/models/`; `tests/models/test_domain_generalization.py`.
- **[R6] Evaluation and development baseline artifacts.** `src/argus/evaluation/metrics.py`, `confidence_intervals.py`, `baseline_uncertainty.py`; `results/baselines/` and `results/diagnostics/` study reports and metric files for Days 12, 13, 15, 16, 17, 19, 20, 23 and 24; `results/checkpoints/day14_reproducibility_v1/clean_replay_receipt.json` and Days 18/22 synthetic reports; `docs/evaluation_protocol.md`; `docs/baseline_uncertainty_protocol.md`.
- **[R7] Noise tooling and historical experiment.** `src/argus/audio/noise_augmentation.py`, `due_demand_augmentation.py` and `noise_lineage.py`; `src/argus/models/due_demand_b5.py`; `configs/experiments/due_demand_b5_augmentation_v1.toml`; `configs/data/demand_archive_roles_v1.toml`; `docs/day37_review.md`; `results/checkpoints/day37_due_demand_b5_v1/{report.json,section_metrics.csv,snr_degradation_metrics.csv}`; Days 25, 30 and 31 checkpoint reports.
- **[R8] Scoring and corrections.** `docs/decisions/ADR-009-score-standardisation-fit-role.md`; `src/argus/evaluation/score_standardization.py` and `temporal_aggregation.py`; `scripts/run_b5_scoring_ablation.py`; `scripts/verify_b5_window_export.py`; `results/experiments/day39_temporal_aggregation_v1/`, `b5_window_export_v1/` and `b5_scoring_ablation_v1/`; `results/baselines/day40_pretrained_b4_and_window_ablation_v1/b4_section_metrics.csv` and adjacent report/config evidence; `src/argus/models/pretrained_embeddings.py`; `configs/models/pretrained_b4_v1.toml`.
- **[R9] Audit reconciliation.** `docs/audits/forensic_audit_2026_10_27_v1/day40_correction_note.md`; `docs/audits/project_status_2026_11_07_v1/audit.md` and `findings.csv`; `docs/audits/gate0_reconciliation_2026_11_07_v1/{decision_record.json,acceptance_matrix.csv,gate_crosswalk.csv}`; `docs/audits/gate0_ai_review_2026_11_09_v1/recommendation_record.json`.
- **[R10] Prospective B5 and operations.** `docs/audits/d4_d5_followthrough_2026_11_11_v1/review.md`; `docs/audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.md`; v1/v2/v3 metadata, waveform and training-noise `closure.json` records under `docs/audits/`; `docs/b5_training_noise_and_paired_comparison.md`; `docs/b5_paired_fit_runner.md`; `docs/b5_uncertainty_admission_contract.md`; `src/argus/models/matched_reference_fit_runner.py` and `tests/models/test_matched_reference_fit_runner.py`; `configs/experiments/b5_development_preflight_v1.toml`.
- **[R11] Planning and registration.** `docs/research_questions.md`; `docs/roadmap_2026_10_to_2027_03/{roadmap.md,experiment_registry.csv,research_decisions_required.md}`; `project/issues.json`; `presentation/initial_seminar/content.mjs`.
- **[R12] Edge and execution.** `src/argus/edge/profiling.py` and `quantization_parity.py`; `configs/models/synthetic_edge_profile_gate_v1.toml`; `tests/models/test_edge_profiling.py` and `test_quantization_parity.py`; `pyproject.toml` and repository lock files.

## Literature and benchmark documentation

- **[L1]** H. Purohit et al., “MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection,” DCASE Workshop, 2019. Local `DCASE2019Workshop_Purohit_21.pdf`. [DOI](https://doi.org/10.33682/m76f-d618)
- **[L2]** R. Tanabe et al., “MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions,” 2021. Identified in the project source registry. [arXiv:2105.02702](https://arxiv.org/abs/2105.02702)
- **[L3]** K. Dohi et al., “MIMII DG: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection for Domain Generalization Task,” DCASE Workshop, 2022. Local `2205.13879v2.pdf`. [arXiv:2205.13879](https://arxiv.org/abs/2205.13879)
- **[L4]** Y. Koizumi et al., “ToyADMOS: A Dataset of Miniature-Machine Operating Sounds for Anomalous Sound Detection,” WASPAA, 2019. Local `1908.03299v1.pdf`. [arXiv:1908.03299](https://arxiv.org/abs/1908.03299)
- **[L5]** K. Wilkinghoff et al., “Handling Domain Shifts for Anomalous Sound Detection: A Review of DCASE-Related Work,” 2025. Local `2503.10435v3.pdf`. [arXiv:2503.10435](https://arxiv.org/abs/2503.10435)
- **[L6]** T. Nishida et al., DCASE 2025 Task 2 first-shot and DCASE 2026 Task 2 noise-aware challenge descriptions, 2025 and 2026. Local `2506.10097v2.pdf` and `2606.01578v1.pdf`. [2025 description](https://arxiv.org/abs/2506.10097) · [2026 description](https://arxiv.org/abs/2606.01578)
- **[L7]** G. Jombo and Y. Zhang, “Acoustic-Based Machine Condition Monitoring—Methods and Challenges,” Eng, 2023. Local `Acoustic-Based_Machine_Condition_Monitoring-Method.pdf`. [DOI](https://doi.org/10.3390/eng4010004)
- **[L8]** R. Müller, F. Ritz, S. Illium and C. Linnhoff-Popien, “Acoustic Anomaly Detection for Machine Sounds based on Image Transfer Learning.” Local `101858.pdf`. [DOI](https://doi.org/10.5220/0010185800490056)
- **[L9]** L. Wang and J. Liu, “Noise-Aware Unsupervised Machine Anomalous Sound Detection Using Pre-Trained Acoustic Representations, Dual-Channel Gated Fusion, and Normal-Reference Modeling,” DCASE Challenge technical report, 2026. Local `DCASE2026_Wang_63_t2.pdf`.

## Institutional and seminar material

- **[I1]** `docs/submissions/proposal_proforma_submission_2026-08-20.md` and adjacent project folder `docs/FYP_Proposal_Proforma.pdf`. Completed proposal form and its repository evidence metadata.
- **[I2]** Adjacent project folder `docs/Progress_report.pdf`, `docs/Co-Supervisor Nomination.pdf`, `docs/CEP.pdf` and `docs/SDGs.pdf`. Inspected for documented context and scope.
- **[I3]** Adjacent project folder `docs/initials_ppt_template.pptx` and `docs/Performa_Template.docx`; repository `presentation/initial_seminar/`. Templates and seminar presentation guidance. For exact institutional facts, prefer the completed dated form to a blank template.

# Glossary

| Term | Definition and intuition | Argus relevance and example |
| --- | --- | --- |
| Acoustic anomaly | Sound inconsistent with a learned normal reference | A high score may follow a new whine, a load change or background interference |
| Aliasing | A sampled frequency reappears at a misleading lower frequency | At 16 kHz an unfiltered 10 kHz tone appears near 6 kHz |
| Amplitude and phase | Magnitude and relative position of an oscillation | Two pressure waves can reinforce or cancel at one microphone |
| Anomaly score | A scalar ranking of unusualness | Larger squared B5 distance is more unusual |
| Archive group | Related candidates grouped under their archive identity | DEMAND’s separate training and reserved archive roles |
| Augmentation | A training transformation that changes an allowed example | Add an admitted noise crop at +6 dB |
| Autoencoder | A neural network that reconstructs its input through a latent code | B3 has a 16-dimensional bottleneck |
| Batch normalisation | Trainable affine transform around estimated activation moments | At inference Conv–BN folding uses stored moments |
| Bias and variance | Systematic model error and sensitivity to fitted data | An overly simple reference may miss multiple normal regimes |
| Bootstrap | Resample observational units with replacement to estimate variability | Day 24 paired corresponding source recordings |
| Calibration | Learn an operating decision rule from a dedicated population | B5 fits a threshold from clean calibration normals |
| Clip FPR | Fraction of normal evaluated recordings flagged | Four of 60 is about 0.0667 |
| Clipping | Saturation from insufficient signal headroom | Peak endpoint flags can initiate recording review |
| Confidence interval | An uncertainty interval with a coverage interpretation under assumptions | Day 24 B5-vs-B1 AUC interval crosses zero |
| Convolution and channel | Shared local filter and one response plane | B5 depthwise kernels work per channel |
| Covariance and shrinkage | Joint variation and its stabilisation toward a simple target | Ledoit–Wolf estimates section-normal distance geometry |
| Covariate shift | Changed input distribution with stable conditional label distribution | A shift in microphone gain may approximate it in some settings |
| Data lineage | Identity and transformation ancestry for derived material | Parent ID, SHA-256 and the sample interval [32,000, 64,000) |
| Data leakage | Information crosses a boundary intended to simulate unseen use | Adjacent windows from a single file cross fitting and evaluation roles |
| DFT and FFT | Frequency decomposition and an efficient algorithm for computing it | Argus uses a 1,024-point real FFT |
| Domain and section | A domain is an operating/data distribution; a section is a benchmark grouping | DUE source vs target and section 02 are different axes |
| Domain adaptation | Use declared target information to adjust the detector | Reserved target-normal support belongs to a separate branch |
| Domain generalisation | Train without target information and transfer to a new domain | Model P would be evaluated under a source-only protocol |
| Edge inference | Compute predictions on or near the sensor | A planned Linux board can decide during network loss |
| Embedding | A learned feature vector representing an input | B5 produces 128 coordinates per window |
| Estimand | Precisely defined quantity a study seeks to estimate | Average paired AUC difference over the fixed section/seed/condition panel |
| False alarms per hour | False alert episodes divided by observed normal hours | Three events over ten normal hours gives 0.3/h |
| Feature and label | Numeric input descriptor and known target metadata | Log-mel values are features; section IDs train B5 |
| Fine-tuning and freezing | Update prior model weights or hold them fixed | B4 fixed random weights in Day 40 |
| Gate and receipt | A condition for proceeding and a scoped record of what occurred | The training-noise verification closure does not pass Gate 0 |
| Hann window | Cosine taper used to reduce analysis-frame boundary effects | Applies to each 400-sample STFT frame |
| Hash | Digest of bytes used to check exact identity | A copied file with a different encoding can have a different digest |
| Hop and window | Advance and reservation of a contiguous sample span | Benchmark model window and hop both equal two seconds |
| Idempotency | Repetition leaves the same logical result | A retried event ID remains one stored event |
| IQR | Difference between 75th and 25th percentiles | Robust scale used in historical standardisation diagnostics |
| Latency and throughput | Time per result and results per unit time | p95 latency and sustainable windows/s measure different properties |
| Ledoit–Wolf estimator | Analytic covariance shrinkage method | Fits section embedding reference precision |
| Log-mel and MFCC | Log power by mel band and a cosine transform of those bands | B5 uses the matrix; baseline summaries use both |
| MAC | Multiply-and-accumulate operation | Synthetic convolution MAC counts help compare architectures |
| Mahalanobis distance | Distance adjusted for the covariance structure | Deviation on a tightly constrained embedding axis counts more |
| Manifest and split | Inventory of identities and their assigned use | Query only the role allowed by the protocol |
| Mel filter bank | Overlapping triangular filters on a mel-spaced grid | Reduces 513 bins to 64 bands |
| Noise parent and crop | Original admitted noise recording and selected sample interval | Track archive, digest and bounds for each DEMAND mix |
| Nyquist frequency | Half the sampling rate | An ideal 16 kHz capture represents content below 8 kHz |
| One-class SVM | Kernel method that fits a nominal support boundary | B1 uses an RBF score per section |
| On-device operator | A computation a runtime can execute on the target | Rounded FP32 simulation cannot establish integer kernel support |
| Optimiser and regularisation | Weight-update method and constraint on fitted behaviour | AdamW updates B5 and uses decoupled weight decay |
| Padding and stride | Boundary extension and step between filter positions | Strides reduce feature-map size; frontend STFT does no edge padding |
| Partial AUC | ROC area up to a maximum FPR with declared scaling | Argus uses standardised pAUC up to FPR 0.1 |
| PCM and WAV | Sample encoding and a container that can hold it | Primary decoder expects mono PCM16 WAV |
| Precision and recall | Fraction of flags correct and fraction of anomalies caught | Deployment prevalence can lower precision even with stable recall |
| Provenance | Trace from an artifact to producing source, data and conditions | A later repo commit alone does not identify Day 40 producing code |
| Quantisation | Map values to a coarser numerical representation | INT8 can alter distance ranks near the threshold |
| Receptive field | Input region that can influence an activation | Pooling gives a B5 embedding access to the spatial map |
| Reconstruction loss | Difference between input and reconstructed output | B3 averages squared residuals per window |
| ROC-AUC | Area under the ROC curve, equivalent to pairwise rank accuracy with ties | B5 scored .6292 on historical Day 23 source selection |
| RMS and dB | Square-root mean energy proxy and logarithmic ratio unit | RMS gain sets incremental mix SNR |
| Sample rate and bit depth | Time resolution and amplitude encoding resolution | 16 kHz and signed 16-bit PCM |
| Score standardisation | Transform scores against fit-reference location and scale | ADR-009 retains no score standardisation for planned B5 |
| Seed | Initial pseudo-random state for controlled repeatability | Three paired seeds share the same evaluation recordings |
| Session and physical identity | The capture episode and real equipment provenance | Missing group identities limit inferential scope |
| Spectral leakage | Energy spreads across bins because observation is finite | Hann taper reduces sidelobes |
| STFT | DFT across successive short windows | Produces a time–frequency matrix before mel projection |
| Threshold | Operating cut-off for a decision | A score equal to the calibrated threshold is flagged |
| Transfer learning | Reuse of features learned on a previous task or dataset | A true pretrained B4 arm is still unverified |

# Final revision checklist

- [ ] Explain the project in one sentence, then name the question an approved paired run would answer.
- [ ] Draw source training, selection, calibration and the four protected roles before drawing windows.
- [ ] Derive 32,000 samples, 198 frames, 513 real-FFT bins, 64 mel bands and 166 summary features.
- [ ] Recalculate toy SNR, Mahalanobis score, confusion metrics and standardised partial AUC.
- [ ] Walk from capture reference to threshold and explain normal-only section learning.
- [ ] Name the archived file behind a reported metric. State whether the row is ranking, calibration, historical modelling or device evidence.
- [ ] Explain the Day 37 reference confound, mixed signs, Day 40 random controls, separate B5 export and Section 02 reporting defect.
- [ ] Explain why six generated fits and closed verification grants leave real experimental authority and Gate 0 unchanged.
- [ ] Distinguish a fixture check, a derived-receipt replay, clean builder reproduction and independent reproduction.
- [ ] Explain why portable INT8 runtime, safe local capture and physical hardware measurements are still needed.
- [ ] Rehearse the project claim as unusual sound warranting inspection and answer questions with traceable scope.
