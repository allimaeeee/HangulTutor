"""Audio loading: any browser/CTAT recording format -> mono float32 at the analysis rate."""
import io
import shutil
import subprocess
import wave

import numpy as np
from scipy.signal import resample_poly
from math import gcd


def _read_wav_bytes(data: bytes):
    with wave.open(io.BytesIO(data)) as w:
        n, ch, sw, fs = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 1:
        x = (np.frombuffer(raw, "u1").astype(np.float32) - 128) / 128
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2**31
    elif sw == 3:
        b = np.frombuffer(raw, "u1").reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
             .astype(np.float32) / 2**23)
    else:
        raise ValueError(f"Unsupported WAV sample width {sw}")
    return x.reshape(-1, ch).mean(axis=1), fs


def decode(data: bytes, target_fs: int = 16000):
    """Decode WAV directly; anything else (webm/opus, m4a, mp3, ogg) via ffmpeg."""
    try:
        x, fs = _read_wav_bytes(data)
    except (wave.Error, EOFError):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Non-WAV audio needs ffmpeg installed (or send 16-bit PCM WAV).")
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "wav", "-ac", "1",
                            "-ar", str(target_fs), "pipe:1"], input=data, capture_output=True)
        if p.returncode:
            raise ValueError("Could not decode audio: " + p.stderr.decode(errors="replace")[:200])
        x, fs = _read_wav_bytes(p.stdout)
    return resample(x, fs, target_fs), target_fs


def load(path: str, target_fs: int = 16000):
    with open(path, "rb") as f:
        return decode(f.read(), target_fs)


def resample(x: np.ndarray, fs: int, target: int) -> np.ndarray:
    if fs == target:
        return x.astype(np.float32)
    g = gcd(fs, target)
    return resample_poly(x, target // g, fs // g).astype(np.float32)


def write_wav(path: str, x: np.ndarray, fs: int):
    y = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def wav_bytes(x: np.ndarray, fs: int) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return b.getvalue()
