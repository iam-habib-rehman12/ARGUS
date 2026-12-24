"""Live 16 kHz mono microphone capture for laptop and Raspberry Pi (PSD v3.0, Gate E1).

Supports two backends with a unified chunk-streaming interface:
1. `sounddevice` (PortAudio — works on Windows, macOS, and Linux/Raspberry Pi);
2. `arecord` (ALSA CLI pipe — zero extra Python packages on Raspberry Pi OS).

Also provides a clean WAV-file stream adapter so automated tests and offline demos
exercise the exact same live monitoring loop without needing physical audio hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import shutil
import subprocess
import sys
import time
from typing import Callable, Iterator
import wave

import numpy as np

from argus.audio.matched_reference_waveform_buffers import SAMPLE_RATE_HZ


DEFAULT_CHUNK_SAMPLES = 8_000  # 0.5 s chunks at 16 kHz for responsive Ctrl+C & low latency
DEFAULT_STALL_TIMEOUT_SECONDS = 6.0


class AudioStreamDisconnectedError(RuntimeError):
    """Raised when a live microphone stream disconnects, stalls, or exits unexpectedly."""


@dataclass(frozen=True)
class CapturedAudioChunk:
    """One monotonic chunk of mono 16 kHz audio ready for `EdgeMonitoringAgent.ingest_chunk`."""

    samples_float32: np.ndarray
    timestamp_utc: float
    sequence_index: int
    overflowed: bool = False


def list_audio_input_devices() -> list[dict[str, object]]:
    """List available input devices via `sounddevice` if installed."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is not installed. Run `pip install sounddevice` for live mic capture, "
            "or use `--backend arecord` on Linux/Raspberry Pi."
        ) from exc

    devices = []
    for idx, info in enumerate(sd.query_devices()):
        if int(info.get("max_input_channels", 0)) > 0:
            devices.append(
                {
                    "index": idx,
                    "name": str(info.get("name", "")),
                    "max_input_channels": int(info.get("max_input_channels", 0)),
                    "default_samplerate": float(info.get("default_samplerate", 0.0)),
                }
            )
    return devices


def _parse_device_arg(device: int | str | None) -> int | str | None:
    if isinstance(device, str):
        stripped = device.strip()
        if not stripped:
            return None
        if stripped.isdigit():
            return int(stripped)
        return stripped
    return device


def _resample_linear_mono(
    samples: np.ndarray,
    *,
    source_rate_hz: int,
    target_rate_hz: int,
) -> np.ndarray:
    """Deterministic float32 linear resampling when a mic rejects native 16 kHz capture."""
    if source_rate_hz == target_rate_hz or samples.size == 0:
        return np.asarray(samples, dtype=np.float32)
    target_len = max(1, int(round(samples.size * (float(target_rate_hz) / float(source_rate_hz)))))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float64)
    return np.interp(dst_x, src_x, samples.astype(np.float64)).astype(np.float32)


def measure_audio_level(
    samples: np.ndarray,
    *,
    clipping_threshold: float = 0.999,
    silence_rms_threshold: float = 1.0e-5,
) -> dict[str, object]:
    """Compute peak, RMS, dBFS, and gain guidance for a captured audio buffer."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot measure audio level of an empty buffer")
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1.0e-9)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1.0e-9)))
    clipped = peak >= clipping_threshold
    silent = rms <= silence_rms_threshold

    if clipped:
        status = "CLIPPING — lower microphone gain or move mic slightly farther from machine"
    elif silent:
        status = "SILENT — check mic mute, Windows privacy permission, or selected --mic-device"
    elif peak < 0.03:
        status = "LOW LEVEL — increase mic gain or move mic closer to machine"
    elif peak > 0.85:
        status = "HOT — close to clipping; consider slightly lowering gain"
    else:
        status = "GOOD — clean headroom for calibration and live monitoring"

    return {
        "samples": int(arr.size),
        "peak_amplitude": round(peak, 6),
        "rms_amplitude": round(rms, 6),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "clipping_detected": clipped,
        "silence_detected": silent,
        "assessment": status,
    }


def iter_sounddevice_chunks(
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    device: int | str | None = None,
    duration_seconds: float | None = None,
    max_queue_chunks: int = 32,
    stall_timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS,
    poll_timeout_seconds: float = 1.0,
) -> Iterator[CapturedAudioChunk]:
    """Yield continuous mono float32 chunks from a live microphone using `sounddevice`.

    Prefers native `sample_rate_hz` (16 kHz); if the hardware driver only supports its
    default rate (e.g. 44.1 kHz / 48 kHz), automatically captures at that rate and
    resamples deterministically to `sample_rate_hz`. Raises
    `AudioStreamDisconnectedError` if the input stream stalls or disconnects, and
    increments `sequence_index` across callback/driver overruns so downstream ring
    buffers discard partial pre-gap windows.
    """
    if stall_timeout_seconds <= 0.0 or poll_timeout_seconds <= 0.0:
        raise ValueError("stall_timeout_seconds and poll_timeout_seconds must be positive")
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is not installed. Install it with `pip install sounddevice` "
            "(or use `--backend arecord` on Linux/Raspberry Pi)."
        ) from exc

    resolved_device = _parse_device_arg(device)
    capture_rate_hz = int(sample_rate_hz)
    try:
        sd.check_input_settings(
            device=resolved_device,
            channels=1,
            dtype="float32",
            samplerate=capture_rate_hz,
        )
    except Exception:
        info = sd.query_devices(resolved_device, kind="input")
        capture_rate_hz = int(round(float(info["default_samplerate"])))

    capture_blocksize = max(
        256,
        int(round(chunk_samples * (float(capture_rate_hz) / float(sample_rate_hz)))),
    )

    chunk_queue: queue.Queue[tuple[np.ndarray, float, bool]] = queue.Queue(
        maxsize=max_queue_chunks
    )
    dropped_in_callback = 0

    def _callback(indata: np.ndarray, frames: int, _time_info, status) -> None:
        nonlocal dropped_in_callback
        del frames
        now = time.time()
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        overflow = bool(status and getattr(status, "input_overflow", False))
        try:
            chunk_queue.put_nowait((mono, now, overflow))
        except queue.Full:
            dropped_in_callback += 1

    seq = 0
    total_samples_target = (
        int(round(duration_seconds * sample_rate_hz))
        if duration_seconds is not None
        else None
    )
    samples_emitted = 0
    max_empty_polls = max(1, int(round(float(stall_timeout_seconds) / float(poll_timeout_seconds))))
    consecutive_empty = 0

    with sd.InputStream(
        samplerate=capture_rate_hz,
        channels=1,
        dtype="float32",
        blocksize=capture_blocksize,
        device=resolved_device,
        callback=_callback,
    ) as active_stream:
        while total_samples_target is None or samples_emitted < total_samples_target:
            try:
                mono, ts, overflow = chunk_queue.get(timeout=poll_timeout_seconds)
                consecutive_empty = 0
            except queue.Empty:
                consecutive_empty += 1
                if not getattr(active_stream, "active", True) or consecutive_empty >= max_empty_polls:
                    raise AudioStreamDisconnectedError(
                        f"Microphone input stream stalled or disconnected for >= {stall_timeout_seconds:.1f}s "
                        f"(device={resolved_device!r})"
                    ) from None
                continue
            if dropped_in_callback > 0:
                print(
                    f"[mic] Warning: audio queue overrun dropped {dropped_in_callback} chunk(s); "
                    f"advancing sequence index to invalidate partial window.",
                    file=sys.stderr,
                )
                seq += dropped_in_callback
                dropped_in_callback = 0
            if overflow:
                print(
                    "[mic] Warning: hardware input overflow detected; advancing sequence index.",
                    file=sys.stderr,
                )
                seq += 1
            if capture_rate_hz != sample_rate_hz:
                mono = _resample_linear_mono(
                    mono,
                    source_rate_hz=capture_rate_hz,
                    target_rate_hz=sample_rate_hz,
                )
            chunk_duration_s = float(mono.size) / float(sample_rate_hz)
            start_ts = ts - chunk_duration_s
            yield CapturedAudioChunk(
                samples_float32=mono,
                timestamp_utc=start_ts,
                sequence_index=seq,
                overflowed=overflow,
            )
            seq += 1
            samples_emitted += int(mono.size)


def iter_arecord_chunks(
    *,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    alsa_device: str | None = None,
    duration_seconds: float | None = None,
) -> Iterator[CapturedAudioChunk]:
    """Yield continuous mono float32 chunks on Linux / Raspberry Pi via `arecord` (ALSA)."""
    if shutil.which("arecord") is None:
        raise RuntimeError(
            "`arecord` was not found on PATH. Use `--backend sounddevice` on Windows/macOS, "
            "or install `alsa-utils` on Raspberry Pi OS."
        )

    cmd = [
        "arecord",
        "-q",
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        str(int(sample_rate_hz)),
    ]
    if alsa_device:
        cmd.extend(["-D", str(alsa_device)])

    bytes_per_chunk = int(chunk_samples) * 2
    total_samples_target = (
        int(round(duration_seconds * sample_rate_hz))
        if duration_seconds is not None
        else None
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    seq = 0
    samples_emitted = 0
    try:
        while total_samples_target is None or samples_emitted < total_samples_target:
            raw = proc.stdout.read(bytes_per_chunk)
            if not raw:
                ret = proc.poll()
                if ret not in (None, 0) and (
                    total_samples_target is None or samples_emitted < total_samples_target
                ):
                    err_text = ""
                    if proc.stderr is not None:
                        err_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    raise AudioStreamDisconnectedError(
                        f"`arecord` exited unexpectedly (code={ret}): "
                        f"{err_text or 'USB audio device disconnected'}"
                    )
                break
            usable = len(raw) - (len(raw) % 2)
            if usable <= 0:
                break
            arr = (
                np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
            )
            chunk_duration_s = float(arr.size) / float(sample_rate_hz)
            yield CapturedAudioChunk(
                samples_float32=arr,
                timestamp_utc=time.time() - chunk_duration_s,
                sequence_index=seq,
                overflowed=False,
            )
            seq += 1
            samples_emitted += int(arr.size)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def iter_reconnecting_audio_chunks(
    stream_factory: Callable[[], Iterator[CapturedAudioChunk]],
    *,
    max_reconnects: int = 3,
    retry_delay_seconds: float = 2.0,
    on_disconnect: Callable[[Exception, int], None] | None = None,
) -> Iterator[CapturedAudioChunk]:
    """Wrap a live audio chunk iterator with bounded reconnect & monotonic sequence gaps.

    Whenever `stream_factory()` raises `AudioStreamDisconnectedError` or `OSError`,
    logs the disconnect, waits `retry_delay_seconds`, and reopens the stream while
    advancing `sequence_index` by +1 across the reconnect boundary so `StreamingAudioBuffer`
    discards any incomplete pre-disconnect audio instead of stitching across the outage.
    """
    if max_reconnects < 0 or retry_delay_seconds < 0.0:
        raise ValueError("max_reconnects and retry_delay_seconds must be non-negative")

    attempts = 0
    global_seq = 0
    while True:
        prev_local_seq: int | None = None
        try:
            for chunk in stream_factory():
                if prev_local_seq is not None:
                    delta = max(1, chunk.sequence_index - prev_local_seq)
                    global_seq += delta
                prev_local_seq = chunk.sequence_index
                yield CapturedAudioChunk(
                    samples_float32=chunk.samples_float32,
                    timestamp_utc=chunk.timestamp_utc,
                    sequence_index=global_seq,
                    overflowed=chunk.overflowed,
                )
            return
        except (AudioStreamDisconnectedError, OSError) as exc:
            attempts += 1
            if on_disconnect is not None:
                on_disconnect(exc, attempts)
            else:
                print(
                    f"[mic] Disconnect/stall detected (attempt {attempts}/{max_reconnects}): {exc}",
                    file=sys.stderr,
                )
            if attempts > max_reconnects:
                raise AudioStreamDisconnectedError(
                    f"Microphone failed to recover after {max_reconnects} reconnect attempt(s): {exc}"
                ) from exc
            # Leave an explicit +2 sequence gap across the disconnect so partial buffers are invalidated
            global_seq += 2
            if retry_delay_seconds > 0.0:
                time.sleep(retry_delay_seconds)


def iter_wav_chunks(
    wav_paths: list[str] | tuple[str, ...],
    *,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    realtime: bool = False,
    start_timestamp_utc: float | None = None,
) -> Iterator[CapturedAudioChunk]:
    """Replay mono 16 kHz PCM16 WAV files through the exact same live chunk interface."""
    cursor_ts = float(time.time() if start_timestamp_utc is None else start_timestamp_utc)
    seq = 0
    for wav_path in wav_paths:
        with wave.open(str(wav_path), "rb") as stream:
            channels, sampwidth, rate, nframes, comptype, _ = stream.getparams()
            if (channels, sampwidth, rate, comptype) != (1, 2, SAMPLE_RATE_HZ, "NONE"):
                raise ValueError(
                    f"WAV file {wav_path} must be mono 16 kHz PCM16; got "
                    f"{(channels, sampwidth, rate, comptype)}"
                )
            remaining = nframes
            while remaining > 0:
                to_read = min(chunk_samples, remaining)
                raw = stream.readframes(to_read)
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                yield CapturedAudioChunk(
                    samples_float32=arr,
                    timestamp_utc=cursor_ts,
                    sequence_index=seq,
                    overflowed=False,
                )
                dt = float(arr.size) / float(SAMPLE_RATE_HZ)
                if realtime:
                    time.sleep(dt)
                cursor_ts += dt
                seq += 1
                remaining -= int(arr.size)


def record_audio_duration(
    duration_seconds: float,
    *,
    backend: str = "auto",
    device: int | str | None = None,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> np.ndarray:
    """Capture `duration_seconds` of mono 16 kHz float32 audio for 'Learn Normal' calibration."""
    if duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive")
    chunks: list[np.ndarray] = []
    for chunk in open_live_audio_stream(
        backend=backend,
        device=device,
        sample_rate_hz=sample_rate_hz,
        chunk_samples=chunk_samples,
        duration_seconds=duration_seconds,
    ):
        chunks.append(chunk.samples_float32)
    if not chunks:
        raise RuntimeError("No audio samples were captured from the input device")
    target_samples = int(round(duration_seconds * sample_rate_hz))
    merged = np.concatenate(chunks, axis=0)
    return merged[:target_samples].astype(np.float32, copy=False)


def open_live_audio_stream(
    *,
    backend: str = "auto",
    device: int | str | None = None,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    duration_seconds: float | None = None,
) -> Iterator[CapturedAudioChunk]:
    """Select the requested live capture backend (`sounddevice`, `arecord`, or `auto`)."""
    choice = backend.lower().strip()
    if choice == "auto":
        try:
            import sounddevice  # noqa: F401

            choice = "sounddevice"
        except ImportError:
            if shutil.which("arecord") is not None:
                choice = "arecord"
            else:
                raise RuntimeError(
                    "No live microphone backend available. Install `sounddevice` "
                    "(`pip install sounddevice`) on Windows/macOS/Linux, or install "
                    "`alsa-utils` (`arecord`) on Raspberry Pi OS."
                ) from None

    if choice == "sounddevice":
        return iter_sounddevice_chunks(
            sample_rate_hz=sample_rate_hz,
            chunk_samples=chunk_samples,
            device=device,
            duration_seconds=duration_seconds,
        )
    if choice == "arecord":
        return iter_arecord_chunks(
            sample_rate_hz=sample_rate_hz,
            chunk_samples=chunk_samples,
            alsa_device=str(device) if device is not None else None,
            duration_seconds=duration_seconds,
        )
    raise ValueError(f"Unsupported capture backend {backend!r}; use 'auto', 'sounddevice', or 'arecord'")
