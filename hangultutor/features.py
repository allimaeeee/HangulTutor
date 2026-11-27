"""Feature extraction: waveform envelope, spectrogram, MFCC, voicing/f0, LPC formants."""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dct
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, sosfiltfilt

from .config import Config


@dataclass
class Features:
    fs: int
    hop: int
    n_frames: int
    energy_db: np.ndarray      # (T,)  frame RMS in dB (relative scale)
    voicing: np.ndarray        # (T,)  0..1 normalised autocorrelation peak
    f0: np.ndarray             # (T,)  Hz, NaN when unvoiced
    spec_db: np.ndarray        # (F,T) magnitude spectrogram in dB
    mfcc: np.ndarray           # (n_mfcc,T)
    formants: np.ndarray       # (T,3) Hz, NaN where not measurable
    centroid: np.ndarray       # (T,)  spectral centroid Hz

    @property
    def hop_ms(self):
        return 1000.0 * self.hop / self.fs


def _mel_fb(n_mels, n_fft, fs):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(40), mel(fs / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / fs)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


_FB_CACHE = {}


def extract(x: np.ndarray, cfg: Config) -> Features:
    fs = cfg.sample_rate
    n = int(fs * cfg.frame_ms / 1000)
    hop = int(fs * cfg.hop_ms / 1000)
    x = np.asarray(x, np.float32)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    # pad so frame t is centred on sample t*hop
    xp = np.pad(x, (n // 2, n // 2))
    frames = sliding_window_view(xp, n)[::hop].astype(np.float64)
    T = frames.shape[0]

    energy_db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)

    # --- spectrogram / mel / MFCC ---
    n_fft = 512
    win = np.hamming(n)
    spec = np.abs(np.fft.rfft(frames * win, n_fft, axis=1)) ** 2          # (T, F)
    key = (cfg.n_mels, n_fft, fs)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _mel_fb(cfg.n_mels, n_fft, fs)
    mel_db = 10 * np.log10(spec @ _FB_CACHE[key].T + 1e-10)
    mel_db = np.maximum(mel_db, mel_db.max() - 70)
    mfcc = dct(mel_db, type=2, norm="ortho", axis=1)[:, 1:cfg.n_mfcc + 1].T
    spec_db = 10 * np.log10(spec.T + 1e-10)
    spec_db = np.maximum(spec_db, spec_db.max() - 80)
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    centroid = (spec @ freqs) / (spec.sum(axis=1) + 1e-12)

    # --- autocorrelation (voicing, f0, LPC) on pre-emphasised frames ---
    pre = np.concatenate([frames[:, :1], frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1) * win
    ac = np.fft.irfft(np.abs(np.fft.rfft(pre, 2 * n, axis=1)) ** 2, axis=1)[:, :n]
    # voicing / f0: separate 30 ms window on the low-passed (<1 kHz), NOT pre-emphasised signal. A 25 ms window holds
    # <3 periods of a ~100 Hz male voice and pre-emphasis buries the fundamental, so the LPC frames are unsuitable.
    n2 = int(fs * 0.030)
    xl = sosfiltfilt(butter(4, 1000, btype="low", fs=fs, output="sos"), x.astype(np.float64))
    xp2 = np.pad(xl, (n2 // 2, n2 // 2))
    fr2 = sliding_window_view(xp2, n2)[::hop][:T] * np.hanning(n2)
    if fr2.shape[0] < T:
        fr2 = np.pad(fr2, ((0, T - fr2.shape[0]), (0, 0)))
    ac2 = np.fft.irfft(np.abs(np.fft.rfft(fr2, 2 * n2, axis=1)) ** 2, axis=1)[:, :n2]
    w = np.hanning(n2)
    wac = np.correlate(w, w, "full")[n2 - 1:]
    wac = wac / wac[0]                                               # undo the window's bias toward short lags
    lo, hi = int(fs / 400), min(int(fs / 70), n2 - 1)
    seg = ac2[:, lo:hi] / (ac2[:, :1] + 1e-12) / wac[lo:hi]
    lag = seg.argmax(axis=1) + lo
    voicing = np.clip(seg.max(axis=1), 0, 1)
    f0 = np.where(voicing > 0.45, fs / lag, np.nan)
    if cfg.formant_backend != "lpc":                                  # Praat's pitch tracker: far better at telling noise from voicing
        pv = _praat_pitch(x, fs, hop, T)
        if pv is not None:
            voicing, f0 = pv

    # --- LPC formants on voiced, reasonably loud frames ---
    formants = np.full((T, 3), np.nan)
    loud = energy_db > energy_db.max() - 35
    for t in np.where((voicing > 0.45) & loud)[0]:
        r = ac[t, :cfg.lpc_order + 1].copy()
        r[0] *= 1.0001
        try:
            a = solve_toeplitz(r[:-1], r[1:])
        except np.linalg.LinAlgError:
            continue
        roots = np.roots(np.concatenate([[1], -a]))
        roots = roots[np.imag(roots) > 0.01]
        fr = np.angle(roots) * fs / (2 * np.pi)
        bw = -np.log(np.abs(roots)) * fs / np.pi
        ok = (fr > 90) & (fr < fs / 2 - 300)
        fr, bw = fr[ok], bw[ok]
        order = np.argsort(fr)
        fr, bw = fr[order], bw[order]
        strong = fr[bw < 400]                      # F1/F2 must be sharp peaks
        if len(strong) >= 3:
            formants[t] = strong[:3]
        elif len(strong) == 2:                     # F3 is weak in noisy audio: allow a broader peak above F2
            weak = fr[(bw < 1000) & (fr > strong[1] + 300)]
            if len(weak):
                formants[t] = [strong[0], strong[1], weak[0]]
    formants = _nan_median(formants, 5)
    if cfg.formant_backend != "lpc":
        pf = _praat_formants(x, fs, hop, T, (voicing > 0.45) & loud, cfg)
        if pf is not None:
            formants = pf
        elif cfg.formant_backend == "praat":
            raise RuntimeError("formant_backend='praat' but praat-parselmouth is not installed")
    return Features(fs, hop, T, energy_db, voicing, f0, spec_db, mfcc, formants, centroid)


def praat_available() -> bool:
    try:
        import parselmouth  # noqa: F401
        return True
    except ImportError:
        return False


def _praat_pitch(x, fs, hop, T):
    """(voicing strength 0..1, f0 Hz or NaN) per frame from Praat's autocorrelation pitch tracker, or None."""
    try:
        import parselmouth
    except ImportError:
        return None
    snd = parselmouth.Sound(np.asarray(x, np.float64), sampling_frequency=fs)
    pit = snd.to_pitch_ac(time_step=hop / fs, pitch_floor=60.0, pitch_ceiling=450.0, voicing_threshold=0.45)
    sel = pit.selected_array
    times = np.arange(T) * hop / fs
    # frame k of the Pitch object is centred at pit.get_time_from_frame_number(k+1): sample by nearest centre
    centres = np.array([pit.get_time_from_frame_number(k + 1) for k in range(len(sel))])
    idx = np.clip(np.searchsorted(centres, times), 0, len(sel) - 1)
    near = np.where(np.abs(centres[np.maximum(idx - 1, 0)] - times) < np.abs(centres[idx] - times), np.maximum(idx - 1, 0), idx)
    freq, strength = sel["frequency"][near], sel["strength"][near]
    voiced = freq > 0
    return np.where(voiced, np.clip(strength, 0, 1), 0.0), np.where(voiced, freq, np.nan)


def _praat_formants(x, fs, hop, T, mask, cfg):
    """Burg formants via Praat (parselmouth). Tries several ceilings, keeps the steadiest track.
    Returns None if parselmouth is unavailable."""
    try:
        import parselmouth
    except ImportError:
        return None
    snd = parselmouth.Sound(np.asarray(x, np.float64), sampling_frequency=fs)
    times = np.arange(T) * hop / fs
    best, best_cost = None, np.inf
    for ceil in cfg.praat_ceilings:
        fm = snd.to_formant_burg(time_step=hop / fs, max_number_of_formants=5, maximum_formant=ceil,
                                 window_length=0.025, pre_emphasis_from=50.0)
        track = np.full((T, 3), np.nan)
        for t in np.where(mask)[0]:
            vals = [fm.get_value_at_time(k, float(times[t])) for k in (1, 2, 3)]
            if all(np.isfinite(vals)):
                track[t] = vals
        ok = np.isfinite(track[:, 0])
        if ok.sum() < 3:
            continue
        b = 26.81 / (1 + 1960.0 / track[:, :2]) - 0.53
        d = np.abs(np.diff(b, axis=0))
        both = ok[1:] & ok[:-1]
        jitter = float(np.mean(d[both].sum(axis=1))) if both.any() else 9.0
        cost = jitter + 2.0 * (1 - ok.sum() / max(mask.sum(), 1))      # steady AND mostly present
        if cost < best_cost:
            best, best_cost = track, cost
    return None if best is None else _nan_median(best, 5)


def _nan_median(a, k):
    out = np.full_like(a, np.nan)
    h = k // 2
    for t in range(len(a)):
        w = a[max(0, t - h): t + h + 1]
        if np.isfinite(w).any(axis=0).all() and np.isfinite(a[t]).all():
            out[t] = np.nanmedian(w, axis=0)
    return out


def speech_runs(feat: Features, min_gap_ms: float, min_len_ms: float = 60):
    """Voice-activity runs as (start_frame, end_frame_exclusive); gaps shorter than min_gap_ms merge."""
    e = feat.energy_db
    floor = np.percentile(e, 3)                      # low percentile: dense speech has little true silence
    thr = min(max(floor + 12, e.max() - 40), e.max() - 30)   # never above peak-30 dB, or dense speech gets cut off
    act = e > thr
    runs, t = [], 0
    while t < len(act):
        if act[t]:
            s = t
            while t < len(act) and act[t]:
                t += 1
            runs.append([s, t])
        else:
            t += 1
    gap = int(min_gap_ms / feat.hop_ms)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    ml = int(min_len_ms / feat.hop_ms)
    return [tuple(r) for r in merged if r[1] - r[0] >= ml]


def noise_snr_db(feat: Features) -> float:
    e = feat.energy_db
    return float(np.percentile(e, 95) - np.percentile(e, 10))


def waveform_peaks(x: np.ndarray, n_bins: int = 400):
    """Min/max per bin for drawing the waveform without shipping every sample."""
    if len(x) == 0:
        return {"min": [], "max": []}
    idx = np.array_split(np.arange(len(x)), min(n_bins, len(x)))
    return {"min": [round(float(x[i].min()), 4) for i in idx], "max": [round(float(x[i].max()), 4) for i in idx]}
