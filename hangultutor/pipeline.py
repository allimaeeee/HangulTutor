"""End-to-end analysis: recording + target IPA list (+ optional "next" click times) -> JSON-able result."""
import math
import os

import numpy as np

from . import audio, compare, cta
from . import ipa as ipa_mod
from .config import Config
from .features import extract, noise_snr_db, praat_available, speech_runs, waveform_peaks
from .reference import ReferenceStore, RefClip


def analyze_file(path, targets, **kw):
    cfg = kw.get("cfg") or Config()
    x, _ = audio.load(path, cfg.sample_rate)
    return analyze(x, targets, **kw)


def analyze(x, targets, next_click_ms=None, store=None, cfg=None, out_dir=None, include_visuals=True, include_spectrogram=False,
            hint_level=1):
    """
    x            mono float samples at cfg.sample_rate (use audio.decode / audio.load)
    targets      list of IPA strings, one per word/item, in the order spoken. A string may hold one
                 sound ("a") or several ("kʰa", "tɕʰʌ.ɾɯm"). A bare str is treated as one target.
    next_click_ms  ms from the moment recording started to each "next" click (end of each item).
                 If omitted the recording is split on silence.
    hint_level   attempt number for these items (int, or one int per target): 1 = first try, >=2 = learner already failed
                 the item. Rule errors get a cue that does not name the rule at 1 and the explanation at >=2 (see cta.py).
    """
    cfg = cfg or Config()
    store = store or ReferenceStore(cfg=cfg)
    targets = [targets] if isinstance(targets, str) else list(targets)
    levels = list(hint_level) if isinstance(hint_level, (list, tuple)) else [hint_level] * len(targets)
    levels = (levels + [1] * len(targets))[:len(targets)]
    x = np.asarray(x, np.float32)
    fs = cfg.sample_rate
    full = extract(x, cfg)
    warnings = _quality(x, full)
    if any(w["fatal"] for w in warnings):
        return {"ok": False, "warnings": warnings, "words": []}

    spans, w2 = _word_spans(full, x, len(targets), next_click_ms, cfg)
    warnings += w2
    if spans is None:
        return {"ok": False, "warnings": warnings, "words": []}

    words = []
    for k, (ipa_str, (t0, t1)) in enumerate(zip(targets, spans)):
        words.append(_score_word(ipa_str, x[t0:t1], t0 / fs, cfg, store, out_dir, k, include_visuals,
                                 nominal=(t0 / fs, t1 / fs), spectrogram=include_spectrogram, hint_level=levels[k]))
    if cfg.formant_backend != "lpc" and not praat_available() and any(
            str(w.get("reference_source", "")).startswith("recording") for w in words):
        warnings.append({"code": "no_praat", "fatal": False, "msg": "Real reference recordings are in use but "
                         "praat-parselmouth is not installed: the built-in formant tracker is unreliable on real voices. "
                         "pip install praat-parselmouth"})
    starts = [0.0] + [float(c) for c in (next_click_ms or [])][:max(0, len(targets) - 1)]
    for k, w in enumerate(words):
        # student metrics for the tutor: time from the item's start (Record press, or the previous 'next' click)
        # until speech begins, and accuracy of the word. Without click times only the first item has a known start.
        onset = (w.get("timing") or {}).get("onset_ms_abs")
        known = onset is not None and (next_click_ms or k == 0) and k < len(starts)
        w["response_ms"] = max(0, round(onset - starts[k])) if known else None
        w["accuracy"] = w.get("score")
    ok_words = [w for w in words if w.get("score") is not None]
    overall = float(np.mean([w["score"] for w in ok_words])) if ok_words else 0.0
    return {"ok": True, "overall_score": round(overall, 3), "passed": bool(ok_words) and all(w["passed"] for w in ok_words),
            "pass_threshold": cfg.pass_threshold,
            "summary": [{"target": w["ipa"], "response_ms": w.get("response_ms"), "accuracy": w.get("accuracy"),
                         "passed": w["passed"],
                         "error_category": w.get("error_category") or (None if w["passed"] else "other")} for w in words],
            "words": words, "warnings": warnings,
            "notes": ["Scores are similarity to the stored reference, not a calibrated native-likeness probability."]}


# ------------------------------------------------------------------ quality + segmentation
def _quality(x, feat):
    w = []
    if len(x) < 1600:
        w.append({"code": "too_short", "fatal": True, "msg": "Recording is shorter than 0.1 s."})
        return w
    peak = float(np.abs(x).max())
    if peak < 0.01:
        w.append({"code": "too_quiet", "fatal": True, "msg": "Recording is almost silent; check the microphone."})
    if np.mean(np.abs(x) > 0.99) > 0.005:
        w.append({"code": "clipping", "fatal": False, "msg": "Audio is clipping; speak further from the mic."})
    if noise_snr_db(feat) < 15:
        w.append({"code": "noisy", "fatal": False, "msg": "Background noise is high; results may be unreliable."})
    return w


def _word_spans(full, x, n, clicks, cfg):
    fs, hop = cfg.sample_rate, full.hop
    warn = []
    if clicks:
        c = [int(ms * fs / 1000) for ms in clicks]
        if len(c) == n - 1:
            c.append(len(x))
        if len(c) != n:
            return None, [{"code": "click_mismatch", "fatal": True,
                           "msg": f"{len(clicks)} 'next' clicks for {n} targets (expected {n} or {n - 1})."}]
        pad = int(cfg.click_end_pad_ms * fs / 1000)
        runs = [(a * hop, b * hop) for a, b in speech_runs(full, cfg.word_gap_ms)]
        spans, start = [], 0
        for k, end in enumerate(c):
            end = min(end, len(x))
            lo, hi = start, min(len(x), end + pad)
            # keep the speech run overlapping this click window the most
            best = max(runs, key=lambda r: max(0, min(r[1], end) - max(r[0], lo)), default=None)
            if best is None or min(best[1], end) - max(best[0], lo) <= 0:
                warn.append({"code": "no_speech", "fatal": False, "msg": f"No speech detected for item {k + 1}."})
                spans.append((lo, max(lo + hop, end)))
            else:
                spans.append((max(0, best[0] - int(0.05 * fs)), min(len(x), best[1] + int(0.05 * fs))))
            start = end
        return spans, warn
    runs = [(a * hop, b * hop) for a, b in speech_runs(full, cfg.word_gap_ms)]
    if n == 1:
        if not runs:
            return None, [{"code": "no_speech", "fatal": True, "msg": "No speech detected."}]
        return [(max(0, runs[0][0] - int(0.05 * fs)), min(len(x), runs[-1][1] + int(0.05 * fs)))], warn
    if len(runs) != n:
        return None, [{"code": "segmentation", "fatal": True,
                       "msg": f"Found {len(runs)} spoken chunks but expected {n}; send 'next' click times."}]
    return [(max(0, a - int(0.05 * fs)), min(len(x), b + int(0.05 * fs))) for a, b in runs], warn


# ------------------------------------------------------------------ one word / item
def _score_word(ipa_str, seg, t0_s, cfg: Config, store: ReferenceStore, out_dir, k, visuals, nominal, spectrogram=False, hint_level=1):
    try:
        refs = store.get_all(ipa_str)
    except (ValueError, KeyError) as e:
        return {"ipa": ipa_str, "score": None, "passed": False, "error": str(e), "tokens": [], "feedback": []}
    sf = extract(seg, cfg)
    runs = speech_runs(sf, 1e9, 30)
    if not runs:
        return {"ipa": ipa_str, "score": 0.0, "passed": False, "error": "No speech detected for this item.", "tokens": [], "feedback": []}
    a, b = runs[0][0], runs[-1][1]
    onset_abs_ms = t0_s * 1000 + a * sf.hop_ms                 # when speech actually began, ms from recording start
    pad = int(20 / cfg.hop_ms)
    a, b = max(0, a - pad), min(sf.n_frames, b + pad)
    trimmed = seg[a * sf.hop: b * sf.hop]
    sf = extract(trimmed, cfg)
    trimmed, pauses = _squeeze_pauses(trimmed, sf, cfg)           # long between-word pauses must not stretch sounds
    if pauses:
        sf = extract(trimmed, cfg)

    best = None
    for ref in refs:                                           # closest native model wins (voice/size match)
        r = _score_against(ref, sf, cfg)
        if best is None or r["score"] > best[0]["score"]:
            best = (r, ref)
    res, ref = best

    speech_ms = len(trimmed) / cfg.sample_rate * 1000
    timing = {
        "speech_ms": round(speech_ms), "reference_ms": round(len(ref.audio) / ref.fs * 1000),
        "onset_ms_abs": round(onset_abs_ms),
        "item_ms": round((nominal[1] - nominal[0]) * 1000),
        "pauses": {"count": len(pauses), "total_ms": round(sum(pauses))},
        "duration_score": round(compare._s(abs(math.log(max(speech_ms, 1) / (len(ref.audio) / ref.fs * 1000))), cfg.duration_log_tau), 3),
    }
    f1s, f1r = _first_formant_ms(sf), _first_formant_ms(ref.feat)
    if f1s is not None and f1r is not None:
        timing["first_formant_onset_ms"] = {"student": round(f1s), "reference": round(f1r)}

    score = res["score"]
    passed = score >= cfg.pass_threshold and all(t["ok"] for t in res["tokens"])
    tutor = cta.tutor_feedback(ipa_str, res["tokens"], timing, bool(passed), hint_level)
    passed = tutor["passed"]
    out = {"ipa": ipa_str, "tokens_parsed": ref.tokens, "score": round(score, 3), "passed": bool(passed),
           "reference_source": ref.source, "tokens": res["tokens"], "timing": timing,
           "feedback": tutor["feedback"], "diagnosis": tutor["diagnosis"], "drills": tutor["drills"],
           "rule_environments": tutor["rule_environments"],
           "error_category": None if passed else _category(tutor["diagnosis"], res["tokens"])}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        sp, rp = os.path.join(out_dir, f"item{k}_student.wav"), os.path.join(out_dir, f"item{k}_reference.wav")
        audio.write_wav(sp, trimmed, cfg.sample_rate); audio.write_wav(rp, ref.audio, ref.fs)
        out["audio"] = {"student": sp, "reference": rp}
    if visuals:
        out["visuals"] = {"student": _visual(trimmed, sf, [(t["token"], *t["student_frames"]) for t in res["tokens"]], cfg, spectrogram),
                          "reference": _visual(ref.audio, ref.feat, ref.spans, cfg, spectrogram),
                          "alignment_path": res["path"]}
    return out


def _category(diagnosis, tokens):
    """The 'fail:<category>' suffix CTAT sees: aspiration | pitch | vowel | voicing | other (see compare.CATEGORIES).
    A CTA vowel diagnosis wins; otherwise the most important acoustic problem."""
    if any(d.get("kc") in ("vowels", "vowel_combos") for d in diagnosis):
        return "vowel"
    return compare.error_category(tokens)


def _squeeze_pauses(x, f, cfg, min_ms=250.0, keep_ms=100.0):
    """Shorten silent gaps inside the utterance (breaths, between-word pauses) to keep_ms. Stop closures (<~150 ms) are
    untouched. -> (new_signal, [original pause lengths in ms])."""
    e = f.energy_db
    thr = max(np.percentile(e, 3) + 12, e.max() - 40)
    thr = min(thr, e.max() - 30)
    quiet = e <= thr
    lo, hi, t, n = int(min_ms / f.hop_ms), int(keep_ms / f.hop_ms), 0, len(e)
    pieces, last, lens = [], 0, []
    while t < n:
        if quiet[t]:
            s = t
            while t < n and quiet[t]:
                t += 1
            if t - s >= lo and s > 0 and t < n:                   # internal only
                pieces.append(x[last * f.hop: (s + hi // 2) * f.hop]); last = (t - hi // 2) * f.hop // f.hop
                lens.append((t - s) * f.hop_ms)
        else:
            t += 1
    if not lens:
        return x, []
    pieces.append(x[last * f.hop:])
    return np.concatenate(pieces), lens


def _score_against(ref: RefClip, sf, cfg):
    pi, pj, D = compare.dtw(ref.feat, sf)
    # speaker-size normalisation. Two noisy cues, combined: median F3 ratio (vowel-dependent, tracker-dependent) and
    # f0 ratio ^0.3 (formants scale roughly with f0^0.3 across adult male/female/child voices). Geometric mean, clipped.
    f3s, f3r = sf.formants[:, 2], ref.feat.formants[:, 2]
    cues = []
    if np.isfinite(f3s).sum() >= 3 and np.isfinite(f3r).sum() >= 3:
        cues.append(float(np.nanmedian(f3s) / np.nanmedian(f3r)))
    f0s, f0r = sf.f0[np.isfinite(sf.f0)], ref.feat.f0[np.isfinite(ref.feat.f0)]
    if len(f0s) >= 3 and len(f0r) >= 3:
        cues.append(float((np.median(f0s) / np.median(f0r)) ** 0.3))
    scale = float(np.clip(np.exp(np.mean(np.log(cues))), 0.8, 1.5)) if cues else 1.0
    sspans = []
    for tok, ra, rb in ref.spans:
        js = pj[(pi >= ra) & (pi < rb)]
        sspans.append((int(js.min()), int(js.max()) + 1) if len(js) else (0, 1))
    toks = []
    for k, (tok, ra, rb) in enumerate(ref.spans):
        nxt = k + 1 < len(ref.spans) and ipa_mod.classify(ref.spans[k + 1][0]) == "vowel"
        t = compare.compare_token(tok, ref.feat, (ra, rb), sf, sspans[k], pi, pj, D, scale, cfg,
                                  ref_next=ref.spans[k + 1][1:] if nxt else None, stu_next=sspans[k + 1] if nxt else None)
        t["feedback"] = compare.feedback(t, cfg)
        t["speaker_scale"] = round(scale, 2)
        toks.append(t)
    scored = [t["score"] for t in toks if t["score"] is not None] or [0.0]
    return {"score": float(np.mean(scored)), "tokens": toks,
            "path": [[int(i), int(j)] for i, j in zip(pi[::3], pj[::3])]}


def _first_formant_ms(f):
    ok = np.where(np.isfinite(f.formants[:, 0]))[0]
    return float(ok[0] * f.hop_ms) if len(ok) else None


def _visual(x, f, spans, cfg, spectrogram=False):
    v = {
        "sample_rate": cfg.sample_rate, "hop_ms": f.hop_ms, "duration_s": round(len(x) / cfg.sample_rate, 3),
        "waveform": waveform_peaks(x),
        "envelope_db": np.round(f.energy_db, 1).tolist(),
        "formants_hz": [[None if not math.isfinite(v) else round(float(v)) for v in row] for row in f.formants],
        "f0_hz": [None if not math.isfinite(v) else round(float(v)) for v in f.f0],
        "token_frames": [{"token": t, "label": compare.JAMO.get(ipa_mod.canonical(t), ""), "start": int(a), "end": int(b)}
                         for t, a, b in spans],
    }
    if spectrogram:                                            # ~1 MB per 4 s of audio: beginners don't use it, so opt-in
        v["spectrogram_db"] = {"freq_hz_max": cfg.sample_rate / 2, "data": np.round(f.spec_db, 0).astype(int).tolist()}
    return v
