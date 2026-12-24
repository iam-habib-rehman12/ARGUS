# Argus — 4-Month Edge System Completion Plan (Dec 2026 – Apr 2027)

- **Document ID:** `ARGUS-RMP-EDGE-2026-12-V3`
- **Effective Date:** 2026-12-19
- **Planning Horizon:** 20 December 2026 – 19 April 2027 (16 Weeks / 4 Months)
- **Authoritative Spec:** `docs/project_specification.md` (PSD v3.0) & `docs/decisions/ADR-009-edge-deployment-pivot.md`
- **Core Goal:** Deliver a plug-and-play **Raspberry Pi live industrial acoustic anomaly monitor** that learns any running machine's normal sound in 30–60 seconds and outputs a real-time anomaly score every 2 seconds on a live dashboard.
- **Research Policy:** Offline ML experimentation is **frozen**. Zero new training runs, ablations, or dataset sweeps. Existing recorded benchmarks (`B0`–`B5`, `PANNs`, `Cosine 5-NN`, `DEMAND` noise) serve as the frozen model-selection justification.

---

## Monthly Overview & Engineering Gates

| Month | Window | Focus | Exit Gate |
|---|---|---|---|
| **Month 1** | **20 Dec 2026 – 17 Jan 2027** (Weeks 1–4) | Live Microphone Capture, 2-Second Sliding Scoring & On-Device "Learn Normal" Calibration (verified on laptop mic) | **Gate E1:** Live laptop mic calibrates a real fan/motor in 60s and updates anomaly score every 2s. |
| **Month 2** | **18 Jan 2027 – 14 Feb 2027** (Weeks 5–8) | Pure ONNX Runtime INT8 Edge Runner (no PyTorch) + Live Auto-Updating Operator Dashboard | **Gate E2:** Standalone ONNX-only edge runner + live polling web dashboard pass end-to-end tests. |
| **Month 3** | **15 Feb 2027 – 14 Mar 2027** (Weeks 9–12) | Raspberry Pi Deployment, USB Mic Integration, Systemd Packaging & Hardware Profiling / Endurance Soak | **Gate E3:** Pi runs unattended on live mic, `< 250 ms` inference/window, zero crashes over soak test, full CPU/RAM/thermal report. |
| **Month 4** | **15 Mar 2027 – 19 Apr 2027** (Weeks 13–16) | Real-Machine Field Validation, Thesis Assembly, Live Demo Rehearsal & Defense Readiness | **Gate E4 & E5:** Real-machine false-alarm & live-response report complete; thesis, slides, backup video, and live Pi demo defense-ready. |

---

## Detailed Week-by-Week Plan

### Month 1 — Live Audio Pipeline & On-Device "Learn Normal" Calibration (Week-by-Week & Day-by-Day)
*Goal: Turn Argus into a real-time, machine-agnostic live monitor working end-to-end on a laptop microphone and real physical sound source (Gate E1).*
*Window: 20 December 2026 – 16 January 2027 (4 Weeks / 28 Days).*

#### Week 1 (20 Dec – 26 Dec): Live Core Pipeline & First Real-Mic Test
- **Day 1 (20 Dec) — [DONE] Core 2s Pipeline, Local Calibration & Live Dashboard Skeleton:**
  - Unlock machine-agnostic profiles & 2.0s slices (`streaming.py`, `agent.py`, `storage.py`).
  - Build `src/argus/edge/calibration.py`, `src/argus/edge/mic_capture.py`, `scripts/run_live_monitor.py`, and 2s auto-polling dashboard (`service.py`).
  - Pass `tests/edge/test_live_calibration_and_monitoring.py`.
- **Day 2 (21 Dec) — [DONE] Laptop Mic Setup & Input Verification:**
  - Installed `sounddevice 0.5.6`; enumerated input devices (primary laptop mic: index `2` `Microphone Array (Senary Audio)`).
  - Added automatic hardware sample-rate fallback/resampling (`44.1/48 kHz -> 16 kHz`) and `check-mic` gain/clipping/dBFS diagnostic to `src/argus/edge/mic_capture.py` and `scripts/run_live_monitor.py`.
  - Verified live 4-second `16 kHz` capture (`64,000` samples, zero clipping, quiet room noise floor `RMS -66.2 dBFS`).
- **Day 3 (22 Dec) — First Live Calibration on a Real Sound Source:**
  - Run `calibrate` for `30s` next to a real steady machine (desk fan, PC fan, motor, or pump).
  - Inspect `outputs/profiles/<machine_id>/profile.json` (`accepted_normal_windows`, `loo_score_median`, `loo_score_p95`, `threshold`).
- **Day 4 (23 Dec) — First Live End-to-End Monitoring Run + Browser Dashboard:**
  - Start `scripts/run_monitoring_server.py` and `scripts/run_live_monitor.py monitor`.
  - Observe live 2-second score updates in the browser (`http://127.0.0.1:8000`) during normal operation.
  - Introduce a safe sound change (e.g., light airflow obstruction, speed change, light housing tap) and verify the score jumps above threshold and triggers `UNUSUAL SOUND — INSPECT`.
- **Day 5 (24 Dec) — [DONE] Fix Legacy Edge Smoke Test & Clean Up Edge Edge-Cases:**
  - Fixed `scripts/run_edge_stream_demo.py` (uses frozen DEMAND-trained B5 weights when present + non-degenerate synthetic fallback + realistic noisy normal/anomalous stream) so `tests/edge/test_edge_and_monitoring_mvp.py` is 100% green (`4/4`) and all `tests/edge/` tests pass (`9/9`).
- **Day 6 (25 Dec) — [DONE] Add Live Audio Level / Clipping / Silence Indicator:**
  - Persisted `peak_amplitude` and `rms_amplitude` in `EdgeSliceDecision`, SQLite `scores` schema (with automatic migration for existing DBs), `/api/v1/summary`, console monitor logs, and a live **Audio Signal Level** card on the web dashboard (`RMS` + `Peak` + `OK / SILENT / CLIPPING`).
- **Day 7 (26 Dec) — Week 1 Review & Checkpoint Commit:**
  - Run `python scripts/check_repository.py` and full edge tests.
  - Save Week 1 notes (mic gain setting, observed normal vs. disturbed scores) and commit clean working tree.

#### Week 2 (27 Dec – 02 Jan): Calibration Quality & Threshold Robustness
- **Day 8 (27 Dec) — Test Calibration Duration Sensitivity (20s vs. 45s vs. 60s):**
  - Calibrate the same running machine with `20s`, `45s`, and `60s` durations and compare LOO median/p95 spread and live score stability.
  - Lock the recommended default calibration duration (e.g. `45s`).
- **Day 9 (28 Dec) — [DONE] Outlier Trimming During Calibration:**
  - Added optional LOO outlier rejection (`outlier_trim_count` / `outlier_trim_fraction` in `src/argus/edge/calibration.py` and `--trim-outliers` / `--trim-fraction` in `scripts/run_live_monitor.py`) to drop top anomalous windows during calibration in case someone coughed or bumped the bench while learning normal, while clamping to `min_accepted_windows`.
  - Added `test_calibration_outlier_trimming_prevents_transient_bump_from_inflating_threshold` in `tests/edge/test_live_calibration_and_monitoring.py` confirming a transient bump does not inflate the threshold or pollute the normal bank.
- **Day 10 (29 Dec) — Threshold Sensitivity & Margin Tuning on Real Audio:**
  - Evaluate `quantile` (`0.95` vs `0.99`) and `margin_factor` (`1.15` vs `1.25` vs `1.35`) on recorded real-machine normal + disturbance WAV clips.
  - Lock a sensible default that avoids false alarms in normal running while still catching clear acoustic changes.
- **Day 11 (30 Dec) — Ambient Noise False-Alarm Stress Test:**
  - Run live monitoring next to the calibrated machine for 15–20 minutes while normal room activity happens (talking, footsteps, phone notifications, door closing).
  - Record which transient noises spike a single window vs. trigger a full `k`-of-`n` debounced episode.
- **Day 12 (31 Dec) — [DONE] Debouncer Tuning for 2-Second Cadence:**
  - Added named 2-second cadence debounce presets (`DEBOUNCE_PRESETS_2S` + `resolve_debounce_preset` in `src/argus/edge/streaming.py`: `responsive` = 2-of-3 [4–6s], `balanced` = 3-of-4 [6–8s, new CLI default], `strict` = 4-of-5 [8–10s]) and wired `--debounce-preset` + optional manual overrides into `scripts/run_live_monitor.py`.
  - Added `test_2s_debounce_presets_reject_brief_transients_and_confirm_sustained_shift` in `tests/edge/test_live_calibration_and_monitoring.py`.
- **Day 13 (01 Jan) — [DONE] Multi-Profile Management CLI:**
  - Added `list_saved_machine_profiles` and path-safe `delete_machine_profile` in `src/argus/edge/calibration.py`, plus `list-profiles`, `delete-profile`, and accidental-overwrite protection (`--overwrite`) in `scripts/run_live_monitor.py`.
  - Added `test_multi_profile_cli_list_overwrite_guard_and_delete` in `tests/edge/test_live_calibration_and_monitoring.py`.
- **Day 14 (02 Jan) — Week 2 Review & Checkpoint Commit:**
  - Verify all calibration + debouncing unit tests pass and commit clean changes.

#### Week 3 (03 Jan – 09 Jan): Live Capture Hardening & Offline Resilience
- **Day 15 (03 Jan) — [DONE] Mic Disconnect & Overrun Handling:**
  - Hardened `src/argus/edge/mic_capture.py` with `AudioStreamDisconnectedError`, stream-stall detection (`stall_timeout_seconds`), driver/callback overrun logging + sequence-gap advancement, non-zero `arecord` exit diagnostics, and bounded auto-reconnect (`iter_reconnecting_audio_chunks`) wired into `scripts/run_live_monitor.py` (`--mic-reconnects`, `--mic-retry-delay`).
  - Added `test_mic_disconnect_reconnects_with_sequence_gap_and_fails_closed_after_budget` in `tests/edge/test_live_calibration_and_monitoring.py`.
- **Day 16 (04 Jan) — [DONE] Sliding Window Overlap Option (2s Window / 1s Hop vs 2s Hop):**
  - Added `--hop-seconds` (`default=2.0s` non-overlapping; `1.0s` for 50% overlap) with range validation `(0.0, 2.0]` to `scripts/run_live_monitor.py`.
  - Added `test_sliding_window_overlap_1s_vs_2s_hop_preserves_exact_false_alarms_per_hour` in `tests/edge/test_live_calibration_and_monitoring.py` verifying `StreamingAudioBuffer`, `EdgeMonitoringAgent`, and exact `1.0 FA/hr` accounting under both `2.0s` and `1.0s` hops.
- **Day 17 (05 Jan) — [DONE] Background Non-Blocking HTTP Sync Thread:**
  - Made `EdgeSQLiteOutbox` thread-safe (`threading.RLock`, `check_same_thread=False`), added `BackgroundOutboxSyncer` in `src/argus/edge/outbox.py`, and wired it into `scripts/run_live_monitor.py` so slow or dead networks never block live audio capture or drop mic chunks.
  - Added `test_background_outbox_syncer_is_non_blocking_and_recovers_after_outage` in `tests/edge/test_live_calibration_and_monitoring.py`.
- **Day 18 (06 Jan) — Live Offline-Outage & Recovery Drill:**
  - Run live monitoring for 5 minutes → kill `run_monitoring_server.py` for 2 minutes → trigger a sound disturbance while offline → restart server → verify all buffered scores and the anomaly episode backfill onto the dashboard with zero duplicates.
- **Day 19 (07 Jan) — Operator Event Acknowledgement Endpoint & Button:**
  - Add `POST /api/v1/events/ack` in `storage.py` / `service.py` and a one-click "Acknowledge" button on the dashboard so an operator can clear/acknowledge an inspection alert during the demo.
- **Day 20 (08 Jan) — Real-Time Latency & Resource Logger:**
  - Log p50/p95 preprocessing ms, inference ms, CPU %, and RAM MB from live monitoring sessions to a local JSON summary in `outputs/live_sessions/` to establish the laptop baseline before Month 3 Raspberry Pi comparison.
- **Day 21 (09 Jan) — Week 3 Review & Integration Test Suite:**
  - Write automated end-to-end tests covering background sync, server-down recovery, and event acknowledgement; commit clean tree.

#### Week 4 (10 Jan – 16 Jan): Real-Sound Validation & Gate E1 Sign-Off
- **Day 22 (10 Jan) — Multi-Machine Bench Test (Machine #1 & Machine #2):**
  - Run full calibrate → monitor → disturb → recover cycle on two different real sound sources (e.g., desk fan + hairdryer / workshop motor / water pump) to prove "plug-and-play any machine" works without touching code.
- **Day 23 (11 Jan) — 60-Minute Continuous Laptop Soak Test:**
  - Run `run_live_monitor.py` + `run_monitoring_server.py` continuously for 60 minutes on a running machine.
  - Record total slices scored, dropped audio chunks (target: `0`), RAM drift, and false alarms/hour.
- **Day 24 (12 Jan) — Save Reference Demo WAV Recordings:**
  - Record two clean 60-second 16 kHz mono WAV files of your real machine (`normal_cal.wav` and `normal_to_disturbed_to_normal.wav`) in gitignored `outputs/demo_recordings/` for deterministic debugging and replay testing.
- **Day 25 (13 Jan) — Dashboard UX Polish for Live Demo Readability:**
  - Make the live dashboard readable from across a viva room (clear large status badge, score-vs-threshold bar/gauge, human-readable local timestamps instead of raw Unix epoch floats, last-10-events table).
- **Day 26 (14 Jan) — Clean-Checkout Reproducibility Check:**
  - Verify all automated tests (`python -m unittest discover -s tests/edge -v` and `tests/test_repository_smoke.py`) and `python scripts/check_repository.py` pass with zero warnings or policy violations.
- **Day 27 (15 Jan) — Gate E1 Acceptance Receipt:**
  - Write a short `docs/gate_e1_live_laptop_report.md` summarizing real measured laptop latency, calibration results, 60-minute soak stability, and observed normal vs. disturbance scores.
- **Day 28 (16 Jan) — Month 1 Freeze & Month 2 Kickoff Prep (Gate E1 Closed):**
  - Tag/commit Month 1 milestone and verify hardware procurement list (Raspberry Pi + USB mic + power supply + SD card) is ready ahead of Month 2/3.

---

### Month 2 — Pure ONNX Edge Runtime & Live Auto-Updating Dashboard
*Goal: Eliminate PyTorch from the Raspberry Pi runtime and turn the static HTML page into a demo-ready live monitoring interface.*

- **Week 5 (18 Jan – 24 Jan): PyTorch-Free ONNX Runtime Edge Engine**
  - Create `src/argus/edge/onnx_runtime_engine.py` using **only `onnxruntime` + `numpy`** (zero `torch` imports).
  - Verify exact numerical parity against the PyTorch FP32/INT8 encoder on fixed test inputs (`cosine similarity >= 0.995`, max score drift within tolerance).
  - Create `requirements-pi.txt` containing only the minimal Pi dependencies (`numpy`, `onnxruntime`, `sounddevice` or ALSA, `psutil` optional).

- **Week 6 (25 Jan – 31 Jan): Live Operator Web Dashboard**
  - Upgrade `src/argus/api/service.py` (and optional static assets) so the dashboard auto-updates every **1–2 seconds** via `fetch('/api/v1/summary')` without page reloads:
    - Large live **Status Banner**: `NORMAL` (green) vs. `UNUSUAL SOUND — INSPECT` (red/amber) with the permitted non-diagnostic advisory text.
    - **Live Anomaly Score Readout** + threshold indicator + calibrated machine profile name.
    - **Rolling Real-Time Score Chart** (last 60–120 seconds) with a dashed threshold line and highlighted anomaly episodes.
    - **Live Device Health Card**: Pi CPU %, RAM MB, CPU temperature, inference latency (ms), and dropped audio frames.
    - **Event History & CSV Export** + operator event acknowledgement.

- **Week 7 (01 Feb – 07 Feb): One-Click Calibration & HTTP Sync Polish**
  - Add an HTTP sync worker (`src/argus/edge/http_sync.py`) that drains `EdgeSQLiteOutbox` to `scripts/run_monitoring_server.py` (supports both same-device localhost mode on the Pi and remote server mode over Wi-Fi).
  - Add an optional dashboard button or simple CLI trigger to start a 30–60s machine recalibration cleanly.
  - Add automated integration tests for: offline buffering → server restart → automatic idempotent resync without duplicate scores/events.

- **Week 8 (08 Feb – 14 Feb): Full System Integration & Hardware Prep (Gate E2)**
  - Run full laptop-based integration test: live mic → ONNX-only edge agent → SQLite outbox → live HTTP sync → auto-updating browser dashboard.
  - Confirm Raspberry Pi + USB microphone + power supply + microSD card are procured/borrowed and verified against Linux ALSA compatibility (within PKR 50,000 budget ceiling).
  - **Exit Gate E2:** Pure-ONNX live monitor + live auto-updating dashboard pass all automated and manual checks.

---

### Month 3 — Raspberry Pi Deployment, Packaging & Hardware Benchmarking
*Goal: Get Argus running reliably on the physical Raspberry Pi as a plug-and-play appliance and collect all real hardware metrics.*

- **Week 9 (15 Feb – 21 Feb): Raspberry Pi Bring-Up & Audio Verification**
  - Flash Raspberry Pi OS (64-bit Lite or Desktop), set up Python venv with `requirements-pi.txt`.
  - Verify USB microphone capture at `16 kHz` mono (`arecord -l`, test recording, clipping/gain check, noise floor check).
  - Transfer frozen `b5_frozen_encoder_int8.onnx` and verify live inference on the Pi CPU.

- **Week 10 (22 Feb – 28 Feb): Standalone Appliance Packaging**
  - Create `deploy/pi/` with:
    - `install_pi.sh` — reproducible one-command setup script.
    - `argus-edge.service` and `argus-dashboard.service` — `systemd` units so Argus auto-starts on boot and recovers from crashes.
    - Optional local Wi-Fi / LAN access instructions so any laptop or phone can open `http://<pi-ip>:8000` during the viva.
  - *(Optional bonus if hardware available)*: Add simple GPIO LED indicator (green = normal, red = unusual sound) behind a safe optional flag.

- **Week 11 (01 Mar – 07 Mar): Physical Edge Hardware Benchmarking**
  - Build and run `scripts/benchmark_pi_edge.py` on the Raspberry Pi (and on the laptop for direct comparison) to record genuine, reproducible measurements:
    - Preprocessing latency (log-mel) per 2s window (p50, p95, max ms).
    - ONNX FP32 vs. ONNX INT8 inference latency per 2s window (p50, p95, max ms).
    - End-to-end window latency vs. 2,000 ms real-time budget.
    - Model + normal bank disk size, peak RSS RAM (MB), average/peak CPU (%), and SoC temperature (°C).
  - Save measurements as structured JSON/CSV in `results/edge_benchmarks/`.

- **Week 12 (08 Mar – 14 Mar): Endurance Soak & Network Resilience Testing (Gate E3)**
  - Run a continuous **2–4 hour unattended soak test** on the Raspberry Pi monitoring a running fan/motor:
    - Verify zero crashes, zero memory leaks, and zero dropped audio windows.
    - Disconnect Wi-Fi / stop dashboard server mid-run for 10 minutes, verify local scoring continues uninterrupted in SQLite outbox, then reconnect and verify clean catch-up sync.
  - **Exit Gate E3:** Raspberry Pi appliance runs stably unattended, meets real-time latency (`< 250 ms`/window target), and has recorded hardware benchmark receipts.

---

### Month 4 — Real-Machine Field Validation, Thesis & Viva Defense
*Goal: Validate on real running machinery, write a crisp thesis backed by real numbers, and rehearse a bulletproof live demo.*

- **Week 13 (15 Mar – 21 Mar): Real-Machine Validation Protocol & Runs**
  - Test the calibrated Raspberry Pi on **1–2 safe real rotating machines** (e.g. MUET lab motor/pump or industrial fan) under documented geometry and gain:
    - **Normal-operation stability test:** Measure false alarms per hour across quiet and ambient-noise conditions (conversations, room activity) in separate sessions from calibration.
    - **Safe disturbance response test:** Record live anomaly score traces when safe operational/acoustic changes occur (speed change, light mechanical load change, airflow obstruction, or controlled external noise) to show clear score separation visually.
  - Keep claims strictly honest: report false alarms/hour and qualitative/quantitative score separation without claiming unverified physical fault diagnosis or labelled fault recall.

- **Week 14 (22 Mar – 28 Mar): Thesis Figures, Tables & Drafting (Chapters 1–4)**
  - Generate clean thesis tables & figures directly from saved receipts:
    - Frozen offline model-selection table (`B0`–`B5`, `PANNs`, `Cosine 5-NN`, `DEMAND` noise robustness) explaining *why* `B5 + Cosine 5-NN` was chosen for the Pi.
    - System architecture diagram (Mic → 2s Ring Buffer → Log-Mel → ONNX INT8 B5 → Local Normal Bank → Debouncer → SQLite Outbox → Live Dashboard).
    - Laptop vs. Raspberry Pi latency/RAM/CPU/size comparison table.
    - Real-machine live score timelines (normal vs. disturbance + false-alarm summary).
  - Draft Introduction, Background/Motivation, System Architecture & Methodology, and Offline Model Selection Justification chapters.

- **Week 15 (29 Mar – 04 Apr): Thesis Completion & Clean Verification (Chapters 5–6)**
  - Draft Edge Implementation & Deployment, Real-Machine Validation & Hardware Benchmarks, Limitations, and Conclusion chapters.
  - Run `python scripts/check_repository.py` and full `pytest` suite to ensure a clean, reproducible repository.
  - Submit thesis draft to supervisor for feedback and apply revisions.

- **Week 16 (05 Apr – 19 Apr): Demo Hardening, Backup Media & Viva Rehearsal (Gates E4 & E5)**
  - Prepare the **3-minute live defense demo script**:
    1. Power on the Raspberry Pi next to a portable running motor/fan.
    2. Open the live dashboard on screen (`http://<pi-ip>:8000`).
    3. Run a live 30-second "Learn Normal" calibration (or load the pre-calibrated profile if time is tight).
    4. Show steady green `NORMAL` live scores updating every 2 seconds.
    5. Trigger a safe acoustic change on the running machine and watch the live score spike above threshold and trigger `UNUSUAL SOUND — INSPECT`.
    6. Restore normal operation and watch the episode close cleanly.
  - Record an uncut **backup demo video** in case of hall Wi-Fi or power issues during defense.
  - Prepare viva slides and rehearse Q&A (model choice, why ONNX INT8, why normal-only calibration, why non-diagnostic boundary, false-alarm handling).
  - **Exit Gates E4 & E5:** Real-machine validation documented, thesis finalized, live Pi demo + backup ready for MUET CSE viva defense.

---

## Immediate Next Actions (Start of Week 1)

1. Refactor `src/argus/edge/streaming.py` & `src/argus/edge/agent.py` for generic machine IDs and 2-second sliding score updates.
2. Build `src/argus/edge/calibration.py` ("Learn Normal" 30–60s local bank + threshold).
3. Build `scripts/run_live_edge_monitor.py` for live microphone capture and test it immediately on your laptop.
