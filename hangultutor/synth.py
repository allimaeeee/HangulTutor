"""Formant synthesiser: bootstrap reference audio so the system works before native
recordings are added. Output is crude but has the right spectral structure (formants,
VOT, burst/frication bands, closure) for the comparators. Prefer real recordings."""
import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from . import ipa

FS = 16000
CROSSFADE = int(0.012 * FS)

# (closure_ms, vot_or_frication_ms) per manner, tuned to typical Seoul Korean values
_STOP = {"plain": (60, 40), "aspirated": (80, 90), "tense": (100, 15)}
_AFFR = {"plain": (60, 55), "aspirated": (80, 95), "tense": (100, 40)}
_BURST_BAND = {"p": (500, 2200), "t": (3500, 7200), "k": (1400, 3600), "tɕ": (3000, 6500)}


def _bp(x, lo, hi, order=3):
    sos = butter(order, [lo, min(hi, FS / 2 - 100)], btype="band", fs=FS, output="sos")
    return sosfilt(sos, x)


def _env(n, atk=0.012, rel=0.02):
    e = np.ones(n)
    a, r = min(int(atk * FS), n // 2), min(int(rel * FS), n // 2)
    e[:a] = np.linspace(0, 1, a)
    e[n - r:] = np.linspace(1, 0, r)
    return e


def _source(n, f0, onset_st=0.0):
    f0v = np.linspace(f0 * 1.05, f0 * 0.92, n)
    t = np.arange(n) / FS
    f0v = f0v * 2 ** (onset_st / 12 * np.exp(-t / 0.05))        # pitch perturbation decaying over ~50 ms
    phase = np.cumsum(f0v / FS)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    return lfilter([1], [1, -0.97], pulses) * 20


def _formants(sig, formants, bws=(70, 90, 130)):
    for F, B in zip(formants, bws):
        r = np.exp(-np.pi * B / FS)
        a1, a2 = -2 * r * np.cos(2 * np.pi * F / FS), r * r
        sig = lfilter([1 + a1 + a2], [1, a1, a2], sig)
    return sig


def _voiced(formants, ms, f0, gain=1.0, onset_st=0.0):
    n = int(ms * FS / 1000)
    y = _formants(_source(n, f0, onset_st), formants)
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1            # vowel RMS = 0.1; all noise gains are relative to this
    return y * _env(n) * gain


def _noise(n, lo, hi, gain):
    y = _bp(np.random.default_rng(7).standard_normal(n), lo, hi)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * gain


def token(tok: str, f0=120.0, scale=1.0, onset_st=0.0):
    """-> float32 signal for one IPA token. `scale` multiplies formants (speaker size)."""
    base, mods = ipa.split_base(tok)
    base = ipa.ALIASES.get(base, base)
    cls = ipa.classify(tok)
    long = "ː" in mods
    if cls == "vowel":
        F = np.array(ipa.SEED_VOWEL_FORMANTS[base]) * scale
        return _voiced(F, 330 if long else 220, f0, onset_st=onset_st)
    if cls == "sonorant":
        F = np.array(ipa.SEED_SONORANT_FORMANTS[base]) * scale
        ms = {"m": 110, "n": 110, "ŋ": 110, "ɾ": 70, "l": 90, "j": 90, "w": 90, "ɰ": 90}[base]
        return _voiced(F, ms, f0, gain=0.5 if base in "mnŋ" else 0.8)
    m = ipa.manner(tok)
    if cls == "stop" and ipa.unreleased(tok):
        return np.zeros(int(0.07 * FS))                          # closure only, no release
    if cls == "stop":
        affr = base in ipa.AFFRICATES
        clo, vot = (_AFFR if affr else _STOP)[m]
        lo, hi = _BURST_BAND["tɕ" if affr else base]
        burst = _noise(int(0.012 * FS), lo, hi, 0.12 * (1.5 if m == "tense" else 1.0))
        asp_n = int(vot * FS / 1000)
        asp = _noise(asp_n, (lo if affr else 700), (hi if affr else 4500), 0.05 if affr else 0.03) * _env(asp_n, 0.005, 0.02)
        return np.concatenate([np.zeros(int(clo * FS / 1000)), burst, asp])
    # fricatives
    if base == "h":
        n = int(0.10 * FS)
        return _noise(n, 500, 4500, 0.025) * _env(n)
    ms = 160 if m == "tense" else 130
    n = int(ms * FS / 1000)
    return _noise(n, 4500, 7800, 0.06 * (1.3 if m == "tense" else 1.0)) * _env(n, 0.015, 0.03)


def sequence(tokens: list[str], f0=120.0, scale=1.0):
    """Concatenate tokens with short crossfades. -> (signal, [(token, start_s, end_s)])."""
    out = np.zeros(0)
    spans = []
    prev = None
    for tk in tokens:
        # Seoul Korean: aspirated/tense stops raise vowel-onset f0, plain (lenis) lowers it
        shift = {"aspirated": 3.0, "tense": 2.0, "plain": -2.0}[ipa.manner(prev)] if prev and ipa.classify(prev) == "stop" and not ipa.unreleased(prev) else 0.0
        s = token(tk, f0, scale, shift)
        prev = tk
        if len(out) == 0:
            start = 0
            out = s
        else:
            start = len(out) - CROSSFADE
            ov = min(CROSSFADE, len(s))
            fade = np.linspace(0, 1, ov)
            out[start:start + ov] = out[start:start + ov] * (1 - fade) + s[:ov] * fade
            out = np.concatenate([out, s[ov:]])
        spans.append((tk, start / FS, (start + len(s)) / FS))
    peak = np.abs(out).max() or 1.0
    return (out / peak * 0.5).astype(np.float32), spans


def truth(tokens: list[str], scale=1.0):
    """Ground-truth (F1,F2,F3) per token used to build the synthetic audio (None where undefined).
    Lets synthetic references skip formant *tracking*, whose artifacts on artificial sources are not real signal."""
    out = []
    for tk in tokens:
        base = ipa.ALIASES.get(ipa.split_base(tk)[0], ipa.split_base(tk)[0])
        cls = ipa.classify(tk)
        tbl = ipa.SEED_VOWEL_FORMANTS if cls == "vowel" else ipa.SEED_SONORANT_FORMANTS if cls == "sonorant" else {}
        out.append(tuple(np.array(tbl[base]) * scale) if base in tbl and base not in ipa.NASALS else None)
    return out
