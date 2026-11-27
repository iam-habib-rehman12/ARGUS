"""Check an independently supplied machine WAV buffer for the fixed B5 panel."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import wave

from argus.audio.waveform import WindowBounds, calculate_window_bounds
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent


SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 32_000
RECORDING_WINDOWS = 5
RECORDING_SAMPLES = RECORDING_WINDOWS * WINDOW_SAMPLES


@dataclass(frozen=True)
class VerifiedMachineBounds:
    parent: MachineParent
    sample_rate_hz: int
    sample_count: int
    windows: tuple[WindowBounds, ...]


def verify_machine_waveform_buffer(
    packages: AdmittedPackages, *, file_id: str, operation: str, wav_bytes: bytes,
) -> VerifiedMachineBounds:
    """Apply role checks first, then verify identity, PCM geometry and bounds."""
    parent = packages.machine_for(file_id, operation=operation)
    if type(wav_bytes) is not bytes or hashlib.sha256(wav_bytes).hexdigest() != parent.identity.file_sha256:
        raise ValueError("Waveform SHA-256 differs from the admitted parent")
    try:
        with wave.open(BytesIO(wav_bytes), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
                    stream.getnframes(), stream.getcomptype()) != (
                    1, 2, SAMPLE_RATE_HZ, RECORDING_SAMPLES, "NONE"):
                raise ValueError("Waveform format or sample count differs from the fixed B5 geometry")
            if len(stream.readframes(RECORDING_SAMPLES)) != RECORDING_SAMPLES * 2:
                raise ValueError("Waveform PCM data is truncated")
            if stream.readframes(1):
                raise ValueError("Waveform contains PCM bytes beyond its declared frame count")
    except (wave.Error, EOFError):
        raise ValueError("Waveform buffer is not readable PCM WAV") from None
    windows = calculate_window_bounds(RECORDING_SAMPLES, WINDOW_SAMPLES, WINDOW_SAMPLES, "drop")
    return VerifiedMachineBounds(parent, SAMPLE_RATE_HZ, RECORDING_SAMPLES, windows)
