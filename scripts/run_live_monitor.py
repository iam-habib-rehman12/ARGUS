"""Argus Live Edge Machine Monitor CLI (PSD v3.0, Gate E1).

Supports two plug-and-play operations on laptop or Raspberry Pi:

1. Calibrate ("Learn Normal") on any running machine for 30-60 seconds:
     python scripts/run_live_monitor.py calibrate --machine-id lab-fan-01 --duration 45

2. Monitor live with 2-second anomaly score updates streamed to the dashboard:
     python scripts/run_live_monitor.py monitor --machine-id lab-fan-01 --server-url http://127.0.0.1:8000

Also supports `--wav-files ...` for repeatable offline replay through the exact
same calibration and 2-second live monitoring path, and `--list-devices` to
inspect available microphones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
import wave

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.audio.matched_reference_waveform_buffers import SAMPLE_RATE_HZ, WINDOW_SAMPLES  # noqa: E402
from argus.edge.agent import EdgeMonitoringAgent  # noqa: E402
from argus.edge.calibration import (  # noqa: E402
    CalibratedMachineProfile,
    calibrate_machine_from_audio,
    delete_machine_profile,
    list_saved_machine_profiles,
    load_frozen_b5_encoder,
    load_machine_profile,
    save_machine_profile,
)
from argus.edge.mic_capture import (  # noqa: E402
    AudioStreamDisconnectedError,
    iter_reconnecting_audio_chunks,
    iter_wav_chunks,
    list_audio_input_devices,
    measure_audio_level,
    open_live_audio_stream,
    record_audio_duration,
)
from argus.edge.outbox import (  # noqa: E402
    BackgroundOutboxSyncer,
    EdgeSQLiteOutbox,
    make_http_json_sender,
)
from argus.edge.streaming import DEBOUNCE_PRESETS_2S, resolve_debounce_preset  # noqa: E402
from argus.features.logmel import load_feature_spec  # noqa: E402
from argus.models.compact_cnn import load_compact_cnn_spec  # noqa: E402


DEFAULT_MODEL_CONFIG = REPOSITORY_ROOT / "configs/models/compact_cnn_v1.toml"
DEFAULT_FEATURES_CONFIG = REPOSITORY_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
DEFAULT_FROZEN_STATE = (
    REPOSITORY_ROOT / "outputs/b5_paired_fit_launch_v1/frozen/22082026-treatment.npz"
)
DEFAULT_PROFILES_ROOT = REPOSITORY_ROOT / "outputs/profiles"
DEFAULT_OUTBOX_ROOT = REPOSITORY_ROOT / "outputs/edge_outbox"


def _post_json(url: str, payload: dict[str, object], timeout_s: float = 5.0) -> bool:
    body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, OSError):
        return False


def _read_wav_files_float32(wav_paths: list[str]) -> np.ndarray:
    parts: list[np.ndarray] = []
    for path in wav_paths:
        with wave.open(str(path), "rb") as stream:
            channels, sampwidth, rate, nframes, comptype, _ = stream.getparams()
            if (channels, sampwidth, rate, comptype) != (1, 2, SAMPLE_RATE_HZ, "NONE"):
                raise ValueError(
                    f"WAV file {path} must be mono 16 kHz PCM16; got "
                    f"{(channels, sampwidth, rate, comptype)}"
                )
            raw = stream.readframes(nframes)
            parts.append(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
    if not parts:
        raise ValueError("No WAV files provided")
    return np.concatenate(parts, axis=0)


def _system_telemetry() -> tuple[float, float, float]:
    cpu_pct = 0.0
    ram_mb = 0.0
    try:
        import psutil

        proc = psutil.Process()
        cpu_pct = float(psutil.cpu_percent(interval=None))
        ram_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        free_mb = float(shutil.disk_usage(REPOSITORY_ROOT).free) / (1024.0 * 1024.0)
    except Exception:
        free_mb = 0.0
    return cpu_pct, ram_mb, free_mb


def _register_with_server(
    server_url: str,
    *,
    profile: CalibratedMachineProfile,
    model_config_path: Path,
) -> bool:
    root = server_url.rstrip("/")
    meta = profile.metadata
    now = time.time()
    ok_dev = _post_json(
        f"{root}/api/v1/devices",
        {
            "device_id": meta.machine_id,
            "display_name": meta.display_name,
            "machine_type": meta.machine_type,
            "section": meta.machine_id,
            "location_label": meta.location_label,
            "hardware": meta.hardware,
            "microphone": meta.microphone,
            "software_version": "0.2.0-live-edge",
            "last_seen_utc": now,
        },
    )
    ok_mod = _post_json(
        f"{root}/api/v1/models",
        {
            "model_version_id": meta.model_version_id,
            "model_sha256": meta.encoder_state_sha256,
            "config_sha256": hashlib.sha256(model_config_path.read_bytes()).hexdigest(),
            "training_manifest_sha256": meta.bank_sha256,
            "preprocessing_version": meta.preprocessing_version,
            "scorer_type": f"local_int8_cosine_{meta.k_neighbors}nn",
            "quantization_type": "fp32_b5_encoder_int8_local_bank",
            "threshold": meta.threshold,
            "deployed_at_utc": meta.calibrated_at_utc,
        },
    )
    return ok_dev and ok_mod


def cmd_check_mic(args: argparse.Namespace) -> int:
    print(
        f"[check-mic] Recording {args.duration:.1f}s from mic "
        f"(backend={args.backend}, device={args.mic_device or 'default'})..."
    )
    samples = record_audio_duration(
        float(args.duration),
        backend=args.backend,
        device=args.mic_device,
    )
    report = measure_audio_level(samples)
    report["duration_seconds"] = round(float(samples.size) / float(SAMPLE_RATE_HZ), 2)
    report["sample_rate_hz"] = SAMPLE_RATE_HZ
    if args.save_wav:
        out_path = Path(args.save_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE_HZ)
            wf.writeframes(pcm.tobytes())
        report["saved_wav"] = str(out_path)
    print(json.dumps(report, indent=2))
    return 0


def cmd_list_profiles(args: argparse.Namespace) -> int:
    profiles = list_saved_machine_profiles(Path(args.profiles_root))
    print(json.dumps({"profiles_count": len(profiles), "profiles": profiles}, indent=2))
    return 0


def cmd_delete_profile(args: argparse.Namespace) -> int:
    deleted = delete_machine_profile(Path(args.profiles_root), args.machine_id)
    print(
        json.dumps(
            {
                "status": "deleted",
                "machine_id": args.machine_id,
                "deleted_dir": str(deleted),
            },
            indent=2,
        )
    )
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    profile_dir = Path(args.profiles_root) / args.machine_id
    if (profile_dir / "profile.json").is_file() and not args.overwrite:
        raise FileExistsError(
            f"Profile {args.machine_id!r} already exists at {profile_dir}. "
            f"Pass --overwrite or run `delete-profile --machine-id {args.machine_id}` first."
        )

    model_spec = load_compact_cnn_spec(Path(args.model_config), REPOSITORY_ROOT)
    feature_spec = load_feature_spec(Path(args.features_config), REPOSITORY_ROOT)
    frozen = load_frozen_b5_encoder(Path(args.state_npz), model_spec)

    if args.wav_files:
        print(f"[calibrate] Reading normal WAV files ({len(args.wav_files)} files)...")
        samples = _read_wav_files_float32(args.wav_files)
    else:
        print(
            f"[calibrate] Listening to {args.machine_id!r} running NORMALLY for "
            f"{args.duration:.0f}s (16 kHz mono, backend={args.backend})..."
        )
        samples = record_audio_duration(
            float(args.duration),
            backend=args.backend,
            device=args.mic_device,
        )

    hardware_label = args.hardware or f"{platform.system()} {platform.machine()}"
    profile = calibrate_machine_from_audio(
        samples,
        machine_id=args.machine_id,
        display_name=args.display_name or args.machine_id,
        machine_type=args.machine_type,
        location_label=args.location,
        hardware=hardware_label,
        microphone=args.microphone_label,
        model_version_id=f"b5-demand-local-{args.machine_id}",
        encoder_state_sha256=frozen.state_sha256,
        model_spec=model_spec,
        feature_spec=feature_spec,
        standardizer=frozen.standardizer,
        encoder=frozen.encoder,
        k_neighbors=args.k_neighbors,
        calibration_quantile=args.quantile,
        threshold_margin_factor=args.margin_factor,
        min_threshold_margin=args.min_margin,
        outlier_trim_count=args.trim_outliers,
        outlier_trim_fraction=args.trim_fraction,
    )

    profile_dir = Path(args.profiles_root) / args.machine_id
    meta_path, bank_path = save_machine_profile(profile, profile_dir)
    meta = profile.metadata
    print(
        json.dumps(
            {
                "status": "calibrated",
                "machine_id": meta.machine_id,
                "profile_json": str(meta_path),
                "normal_bank_npz": str(bank_path),
                "accepted_normal_windows": meta.accepted_normal_windows,
                "trimmed_outlier_windows": meta.trimmed_outlier_windows,
                "rejected_clipped_windows": meta.rejected_clipped_windows,
                "rejected_silent_windows": meta.rejected_silent_windows,
                "bank_bytes": profile.bank.nbytes,
                "loo_score_median": round(meta.loo_score_median, 5),
                "loo_score_p95": round(meta.loo_score_p95, 5),
                "threshold": round(meta.threshold, 5),
            },
            indent=2,
        )
    )
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    profile_dir = Path(args.profiles_root) / args.machine_id
    profile = load_machine_profile(profile_dir)
    meta = profile.metadata

    model_spec = load_compact_cnn_spec(Path(args.model_config), REPOSITORY_ROOT)
    feature_spec = load_feature_spec(Path(args.features_config), REPOSITORY_ROOT)
    frozen = load_frozen_b5_encoder(Path(args.state_npz), model_spec)

    outbox_dir = Path(args.outbox_root)
    outbox_dir.mkdir(parents=True, exist_ok=True)
    outbox = EdgeSQLiteOutbox(outbox_dir / f"{meta.machine_id}_outbox.sqlite3")

    preset = resolve_debounce_preset(args.debounce_preset)
    trigger_k = preset.trigger_k if args.trigger_k is None else int(args.trigger_k)
    window_n = preset.window_n if args.window_n is None else int(args.window_n)
    clear_below = preset.clear_below_count if args.clear_below is None else int(args.clear_below)
    cooldown = preset.cooldown_recordings if args.cooldown is None else int(args.cooldown)

    hop_seconds = float(args.hop_seconds)
    hop_samples = int(round(hop_seconds * float(SAMPLE_RATE_HZ)))
    if hop_samples <= 0 or hop_samples > WINDOW_SAMPLES:
        raise ValueError(
            f"--hop-seconds must be in (0.0, 2.0]; got {args.hop_seconds}"
        )

    agent = EdgeMonitoringAgent(
        device_id=meta.machine_id,
        section=meta.machine_id,
        model_version_id=meta.model_version_id,
        model_spec=model_spec,
        feature_spec=feature_spec,
        standardizer=profile.standardizer,
        neighbor_bank=profile.bank,
        threshold=meta.threshold,
        outbox=outbox,
        encoder=frozen.encoder,
        trigger_k=trigger_k,
        window_n=window_n,
        clear_below_count=clear_below,
        cooldown_recordings=cooldown,
        windows_per_slice=1,
        hop_samples=hop_samples,
    )

    sender = make_http_json_sender(args.server_url) if args.server_url else None
    bg_syncer: BackgroundOutboxSyncer | None = None
    if sender is not None:
        bg_syncer = BackgroundOutboxSyncer(
            outbox,
            sender,
            register_fn=lambda: _register_with_server(
                args.server_url,
                profile=profile,
                model_config_path=Path(args.model_config),
            ),
            poll_interval_seconds=0.5,
        )
        bg_syncer.start()
        print(
            f"[monitor] Background HTTP sync worker started -> {args.server_url} "
            f"(non-blocking SQLite WAL outbox)"
        )

    print(
        f"[monitor] Live monitoring {meta.display_name!r} ({meta.machine_id}) | "
        f"window=2.0s hop={hop_seconds:.1f}s | threshold={meta.threshold:.4f} | "
        f"debounce={trigger_k}/{window_n} clear={clear_below} ({preset.name}) | "
        f"bank={profile.bank.window_count} windows ({profile.bank.nbytes} B). Press Ctrl+C to stop."
    )

    if args.wav_files:
        stream = iter_wav_chunks(args.wav_files, realtime=args.realtime)
    else:
        stream = iter_reconnecting_audio_chunks(
            lambda: open_live_audio_stream(
                backend=args.backend,
                device=args.mic_device,
                duration_seconds=args.duration,
            ),
            max_reconnects=args.mic_reconnects,
            retry_delay_seconds=args.mic_retry_delay,
        )

    slices_seen = 0
    last_slice_end_ts = 0.0
    try:
        for chunk in stream:
            decisions = agent.ingest_chunk(
                chunk.samples_float32,
                timestamp_utc=chunk.timestamp_utc,
                sequence_index=chunk.sequence_index,
            )
            for dec in decisions:
                slices_seen += 1
                last_slice_end_ts = max(last_slice_end_ts, dec.end_timestamp_utc)
                state_tag = (
                    "SILENT"
                    if dec.excluded_quality
                    else ("UNUSUAL (INSPECT)" if dec.above_threshold else "NORMAL")
                )
                clip_flag = " CLIP!" if dec.clipping_detected else ""
                print(
                    f"[{time.strftime('%H:%M:%S')}] slice={slices_seen:04d} | "
                    f"score={dec.score:.4f} (tau={dec.threshold:.4f}) | {state_tag:<17} | "
                    f"rms={dec.rms_amplitude:.4f} pk={dec.peak_amplitude:.3f}{clip_flag} | "
                    f"prep={dec.preprocessing_ms:.1f}ms inf={dec.inference_ms:.1f}ms"
                )
                if slices_seen % 5 == 0:
                    cpu, ram, free_mb = _system_telemetry()
                    agent.record_health(
                        timestamp_utc=dec.end_timestamp_utc,
                        cpu_percent=cpu,
                        ram_mb=ram,
                        storage_free_mb=free_mb,
                        connectivity_status=(
                            "online"
                            if (bg_syncer is not None and bg_syncer.is_online)
                            else "offline_buffered"
                        ),
                    )
                if bg_syncer is not None:
                    bg_syncer.notify(clock_utc=dec.end_timestamp_utc)
    except KeyboardInterrupt:
        print()
        print("[monitor] Stopping live monitor cleanly...")
    except AudioStreamDisconnectedError as exc:
        print(f"[monitor] ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        final_ev = agent.debouncer.flush()
        now = time.time()
        if final_ev is not None:
            agent.outbox.enqueue(
                item_uuid=final_ev.event_uuid,
                kind="event",
                payload=final_ev.to_dict(),
                now_utc=now,
            )
        cpu, ram, free_mb = _system_telemetry()
        agent.record_health(
            timestamp_utc=now,
            cpu_percent=cpu,
            ram_mb=ram,
            storage_free_mb=free_mb,
            connectivity_status=(
                "online"
                if (bg_syncer is not None and bg_syncer.is_online)
                else "offline_buffered"
            ),
        )
        if bg_syncer is not None:
            bg_syncer.notify(clock_utc=max(now, last_slice_end_ts))
            pending = bg_syncer.stop_and_drain(timeout_seconds=3.0)
        else:
            pending = outbox.pending_count()
        outbox.close()
        print(
            f"[monitor] Done. Scored {slices_seen} x 2s slices | "
            f"pending outbox items: {pending}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-devices", help="List available microphone input devices.")

    p_lp = sub.add_parser("list-profiles", help="List saved calibrated machine profiles.")
    p_lp.add_argument("--profiles-root", default=str(DEFAULT_PROFILES_ROOT))

    p_dp = sub.add_parser("delete-profile", help="Delete a saved calibrated machine profile.")
    p_dp.add_argument("--machine-id", required=True, help="Machine ID to delete.")
    p_dp.add_argument("--profiles-root", default=str(DEFAULT_PROFILES_ROOT))

    p_chk = sub.add_parser(
        "check-mic",
        help="Capture a short clip from the mic and report RMS, peak, dBFS, and gain guidance.",
    )
    p_chk.add_argument("--duration", type=float, default=5.0, help="Capture duration in seconds (default 5s).")
    p_chk.add_argument("--backend", default="auto", choices=("auto", "sounddevice", "arecord"))
    p_chk.add_argument("--mic-device", default=None, help="Input device index or ALSA name.")
    p_chk.add_argument(
        "--save-wav",
        default=None,
        help="Optional output WAV path inside gitignored outputs/ for inspection.",
    )

    p_cal = sub.add_parser(
        "calibrate", help="Record 30-60s of normal machine audio and save a local profile."
    )
    p_cal.add_argument("--machine-id", required=True, help="Stable machine ID (e.g. lab-fan-01).")
    p_cal.add_argument("--display-name", default="", help="Human-readable machine name.")
    p_cal.add_argument("--machine-type", default="rotating_machine", help="Machine type label.")
    p_cal.add_argument("--location", default="MUET Lab Bench", help="Location label.")
    p_cal.add_argument("--hardware", default="", help="Edge hardware description.")
    p_cal.add_argument("--microphone-label", default="16kHz Mono USB Mic", help="Mic description.")
    p_cal.add_argument("--duration", type=float, default=45.0, help="Calibration duration in seconds (default 45s).")
    p_cal.add_argument("--backend", default="auto", choices=("auto", "sounddevice", "arecord"))
    p_cal.add_argument("--mic-device", default=None, help="Input device index or ALSA name.")
    p_cal.add_argument("--wav-files", nargs="*", default=None, help="Optional 16kHz mono WAV files instead of live mic.")
    p_cal.add_argument("--k-neighbors", type=int, default=5)
    p_cal.add_argument("--quantile", type=float, default=0.95)
    p_cal.add_argument("--margin-factor", type=float, default=1.25)
    p_cal.add_argument("--min-margin", type=float, default=0.015)
    p_cal.add_argument(
        "--trim-outliers",
        type=int,
        default=0,
        help="Drop top N highest-LOO-score transient windows during calibration (e.g., cough or bump).",
    )
    p_cal.add_argument(
        "--trim-fraction",
        type=float,
        default=0.0,
        help="Optional fraction [0.0, 0.5) of highest-LOO-score windows to trim during calibration.",
    )
    p_cal.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing calibrated profile for --machine-id.",
    )
    p_cal.add_argument("--state-npz", default=str(DEFAULT_FROZEN_STATE))
    p_cal.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG))
    p_cal.add_argument("--features-config", default=str(DEFAULT_FEATURES_CONFIG))
    p_cal.add_argument("--profiles-root", default=str(DEFAULT_PROFILES_ROOT))

    p_mon = sub.add_parser(
        "monitor", help="Run live 2-second acoustic anomaly monitoring using a calibrated profile."
    )
    p_mon.add_argument("--machine-id", required=True, help="Calibrated machine ID.")
    p_mon.add_argument("--server-url", default="http://127.0.0.1:8000", help="Monitoring server URL (empty to run offline).")
    p_mon.add_argument("--backend", default="auto", choices=("auto", "sounddevice", "arecord"))
    p_mon.add_argument("--mic-device", default=None, help="Input device index or ALSA name.")
    p_mon.add_argument(
        "--mic-reconnects",
        type=int,
        default=3,
        help="Max automatic reconnect attempts if USB mic disconnects/stalls (default 3).",
    )
    p_mon.add_argument(
        "--mic-retry-delay",
        type=float,
        default=2.0,
        help="Delay in seconds before reopening a disconnected mic stream (default 2.0s).",
    )
    p_mon.add_argument("--duration", type=float, default=None, help="Optional max monitoring duration in seconds.")
    p_mon.add_argument("--wav-files", nargs="*", default=None, help="Optional 16kHz mono WAV files to replay.")
    p_mon.add_argument("--realtime", action="store_true", help="Pace WAV replay in real time.")
    p_mon.add_argument(
        "--hop-seconds",
        type=float,
        default=2.0,
        help="Sliding window hop in seconds (default 2.0s non-overlapping; use 1.0s for 50%% overlap).",
    )
    p_mon.add_argument(
        "--debounce-preset",
        default="balanced",
        choices=tuple(DEBOUNCE_PRESETS_2S.keys()),
        help="2s cadence debounce preset (default: balanced = 3-of-4 slices, 6-8s confirmation).",
    )
    p_mon.add_argument("--trigger-k", type=int, default=None, help="Override k-of-n episode trigger count.")
    p_mon.add_argument("--window-n", type=int, default=None, help="Override k-of-n episode trigger window.")
    p_mon.add_argument("--clear-below", type=int, default=None, help="Override consecutive normal slices to close episode.")
    p_mon.add_argument("--cooldown", type=int, default=None, help="Override cooldown slices before opening a new episode.")
    p_mon.add_argument("--state-npz", default=str(DEFAULT_FROZEN_STATE))
    p_mon.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG))
    p_mon.add_argument("--features-config", default=str(DEFAULT_FEATURES_CONFIG))
    p_mon.add_argument("--profiles-root", default=str(DEFAULT_PROFILES_ROOT))
    p_mon.add_argument("--outbox-root", default=str(DEFAULT_OUTBOX_ROOT))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list-devices":
        print(json.dumps(list_audio_input_devices(), indent=2))
        return 0
    if args.command == "list-profiles":
        return cmd_list_profiles(args)
    if args.command == "delete-profile":
        return cmd_delete_profile(args)
    if args.command == "check-mic":
        return cmd_check_mic(args)
    if args.command == "calibrate":
        return cmd_calibrate(args)
    if args.command == "monitor":
        return cmd_monitor(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
