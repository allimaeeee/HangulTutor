"""Reference store: the system's stored 'correct' pronunciation for each IPA string.

Resolution order for a requested IPA string (e.g. "kʰa"):
  1. a recorded whole-string entry in references/manifest.json  (best; one clip per speaker)
  2. concatenation of recorded per-token entries
  3. formant-synthesised bootstrap (male + female voice)

manifest.json:
{ "entries": { "kʰa": [ {"file": "kha_f1.wav", "speaker": "F1", "source": "...", "license": "...",
                         "segments": [["kʰ", 0.00, 0.12], ["a", 0.12, 0.45]]} ] } }
`segments` (token, start_s, end_s) are required for multi-token recordings; single-token
recordings default to the whole clip.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from . import audio, ipa, synth
from .config import Config
from .features import Features, extract, speech_runs


@dataclass
class RefClip:
    key: str
    tokens: list
    audio: np.ndarray
    fs: int
    spans: list                # [(token, start_frame, end_frame)] in trimmed-clip frames
    feat: Features
    source: str                # "recording:<speaker>" | "synth:<voice>"
    meta: dict = field(default_factory=dict)


def key_of(ipa_str: str):
    toks = ipa.tokenize(ipa_str)
    return toks, "".join(ipa.canonical(t) for t in toks)


class ReferenceStore:
    def __init__(self, root: str = "references", cfg: Config | None = None, allow_synth: bool = True):
        self.root, self.cfg, self.allow_synth = root, cfg or Config(), allow_synth
        self.entries = {}
        mp = os.path.join(root, "manifest.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                self.entries = json.load(f).get("entries", {})
        self._cache = {}

    # ---- public ----
    def get_all(self, ipa_str: str) -> list[RefClip]:
        toks, key = key_of(ipa_str)
        if not toks:
            raise ValueError("Empty IPA target")
        for t in toks:
            ipa.classify(t)                                    # raises on unknown symbols
        if key in self._cache:
            return self._cache[key]
        clips = self._recorded_whole(toks, key) or self._recorded_concat(toks, key)
        if not clips:
            if not self.allow_synth:
                raise KeyError(f"No reference recording for /{ipa_str}/")
            clips = self._synth(toks, key)
        self._cache[key] = clips
        return clips

    def _usable(self, key):
        """Manifest entries that are enabled and whose audio file exists."""
        return [e for e in self.entries.get(key, [])
                if e.get("use", True) and os.path.exists(os.path.join(self.root, e["file"]))]

    # ---- builders ----
    def _recorded_whole(self, toks, key):
        out = []
        for e in self._usable(key):
            x, fs = audio.load(os.path.join(self.root, e["file"]), self.cfg.sample_rate)
            segs = e.get("segments") or ([[toks[0], 0.0, len(x) / fs]] if len(toks) == 1 else None)
            if segs is None:
                continue                                       # multi-token without segments is unusable
            out.append(self._make(key, toks, x, [(t, s, en) for t, s, en in segs], f"recording:{e.get('speaker', '?')}", e))
        return out

    def _recorded_concat(self, toks, key):
        if len(toks) < 2 or not all(self._usable(ipa.canonical(t)) for t in toks):
            return []
        n = min(len(self._usable(ipa.canonical(t))) for t in toks)
        out = []
        for k in range(n):
            sig, spans = np.zeros(0, np.float32), []
            for t in toks:
                e = self._usable(ipa.canonical(t))[k]
                x, fs = audio.load(os.path.join(self.root, e["file"]), self.cfg.sample_rate)
                x, _ = _trim(x, self.cfg)
                spans.append((t, len(sig) / fs, (len(sig) + len(x)) / fs))
                sig = np.concatenate([sig, x])
            out.append(self._make(key, toks, sig, spans, f"recording-concat:{k}", {}))
        return out

    def _synth(self, toks, key):
        out = []
        for name, f0, scale in (("male", 120.0, 1.0), ("female", 205.0, 1.17)):
            x, spans = synth.sequence(toks, f0, scale)
            out.append(self._make(key, toks, x, spans, f"synth:{name}", {}, truth=synth.truth(toks, scale)))
        return out

    def _make(self, key, toks, x, spans_s, source, meta, truth=None):
        x, off = _trim(np.asarray(x, np.float32), self.cfg)
        feat = extract(x, self.cfg)
        hop_s = feat.hop / feat.fs
        spans = []
        for t, s, e in spans_s:
            a = min(feat.n_frames - 1, max(0, int(round((s - off / feat.fs) / hop_s))))
            b = min(feat.n_frames, max(a + 1, int(round((e - off / feat.fs) / hop_s))))
            spans.append((t, a, b))
        if truth:                                               # synthetic: exact formants for the steady centre of each token
            for (t, a, b), tr in zip(spans, truth):
                if tr is not None:
                    c0, c1 = a + (b - a) // 5, max(a + (b - a) // 5 + 1, b - (b - a) // 5)
                    feat.formants[c0:c1] = tr
        return RefClip(key, toks, x, feat.fs, spans, feat, source, meta)


def _trim(x, cfg: Config, pad_ms=20):
    """Strip leading/trailing silence. -> (trimmed, samples_removed_at_start)."""
    f = extract(x, cfg)
    runs = speech_runs(f, 1e9, 20)
    if not runs:
        return x, 0
    a, b = runs[0][0], runs[-1][1]
    pad = int(pad_ms / cfg.hop_ms)
    s = max(0, (a - pad) * f.hop)
    e = min(len(x), (b + pad) * f.hop)
    return x[s:e], s
