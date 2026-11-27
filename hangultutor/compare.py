"""Alignment (DTW) and per-token comparison: waveform envelope, spectrogram/MFCC, formants,
stop-timing (VOT), spectral centroid, duration."""
import math

import numpy as np
from scipy.spatial.distance import cdist

from . import ipa
from .config import Config
from .features import Features


# ---------------------------------------------------------------- alignment
def dtw(ref: Features, stu: Features, step_penalty=2.0):
    """Anchored DTW on MFCCs. -> (path_i, path_j, local_cost_matrix). Vectorised along anti-diagonals (O(N+M) numpy steps),
    so a 10 s sentence takes well under a second."""
    D = cdist(ref.mfcc.T, stu.mfcc.T)
    N, M = D.shape
    C = np.full((N + 1, M + 1), np.inf)
    C[0, 0] = 0
    B = np.zeros((N + 1, M + 1), np.int8)
    for d in range(2, N + M + 1):
        i = np.arange(max(1, d - M), min(N, d - 1) + 1)
        j = d - i
        diag, up, left = C[i - 1, j - 1], C[i - 1, j] + step_penalty, C[i, j - 1] + step_penalty
        best = np.minimum(np.minimum(diag, up), left)
        choice = np.where(diag <= np.minimum(up, left), 0, np.where(up <= left, 1, 2)).astype(np.int8)
        C[i, j] = best + D[i - 1, j - 1]
        B[i, j] = choice
    i, j, pi, pj = N, M, [], []
    while i > 0 and j > 0:
        pi.append(i - 1); pj.append(j - 1)
        b = B[i, j]
        i, j = (i - 1, j - 1) if b == 0 else ((i - 1, j) if b == 1 else (i, j - 1))
    return np.array(pi[::-1]), np.array(pj[::-1]), D


def dtw_reference(D, step_penalty=2.0):
    """Plain double-loop DTW, kept only to verify `dtw` in tests."""
    N, M = D.shape
    C = np.full((N + 1, M + 1), np.inf); C[0, 0] = 0
    B = np.zeros((N + 1, M + 1), np.int8)
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            diag, up, left = C[i - 1, j - 1], C[i - 1, j] + step_penalty, C[i, j - 1] + step_penalty
            if diag <= up and diag <= left:
                C[i, j] = diag + D[i - 1, j - 1]; B[i, j] = 0
            elif up <= left:
                C[i, j] = up + D[i - 1, j - 1]; B[i, j] = 1
            else:
                C[i, j] = left + D[i - 1, j - 1]; B[i, j] = 2
    i, j, pi, pj = N, M, [], []
    while i > 0 and j > 0:
        pi.append(i - 1); pj.append(j - 1)
        b = B[i, j]
        i, j = (i - 1, j - 1) if b == 0 else ((i - 1, j) if b == 1 else (i, j - 1))
    return np.array(pi[::-1]), np.array(pj[::-1])


# ---------------------------------------------------------------- helpers
def bark(f):
    return 26.81 / (1 + 1960.0 / f) - 0.53


def _s(x, tau, quad=False):
    z = x / tau
    return float(math.exp(-(z * z if quad else z)))


def _central(a, b):
    n = b - a
    return a + n // 4, max(a + n // 4 + 1, b - n // 4)


def _med(feat_arr, a, b):
    seg = feat_arr[a:b]
    seg = seg[np.isfinite(seg).all(axis=1)] if seg.ndim == 2 else seg[np.isfinite(seg)]
    return np.median(seg, axis=0) if len(seg) else None


def vot_ms(f: Features, a: int, b: int, extra: int = 12):
    """Time from burst to voicing onset for a stop token spanning frames [a,b).
    Anchored at the first UNVOICED frame (closure/burst) so the previous vowel's voicing, which
    leaks into the first frames of a mid-utterance token, is not mistaken for voicing onset."""
    e = f.energy_db
    end = min(f.n_frames, b + extra)
    lo = max(a - 2, 1)
    start = next((t for t in range(lo, min(a + 10, end)) if f.voicing[t] < 0.45), None)
    if start is None:
        return 0.0                                   # voiced throughout: no measurable lag
    peak = e[a:end].max()
    onset = next((t for t in range(start, end - 2) if (f.voicing[t:t + 3] > 0.5).all() and e[t] > peak - 25), None)
    if onset is None:
        return None
    # burst = first sharp rise above the silence/closure floor before voicing starts (robust to a long preceding pause)
    floor = e[start]
    burst = start
    for t in range(start, onset + 1):
        floor = min(floor, e[t])
        if e[t] > floor + 15:
            burst = t
            break
    return (onset - burst) * f.hop_ms


def noise_centroid(f: Features, a: int, b: int):
    """Median spectral centroid over the loud, unvoiced (burst/frication) frames of a token."""
    sl = slice(a, max(b, a + 1))
    e, v, c = f.energy_db[sl], f.voicing[sl], f.centroid[sl]
    m = (e > e.max() - 20) & (v < 0.45)
    if not m.any():
        m = e > e.max() - 20
    return float(np.median(c[m])) if m.any() else None


def nearest_vowel(f1, f2):
    best = min(ipa.SEED_VOWEL_FORMANTS.items(),
               key=lambda kv: (bark(f1) - bark(kv[1][0])) ** 2 + (bark(f2) - bark(kv[1][1])) ** 2)
    return best[0]


# ---------------------------------------------------------------- per-token comparison
def f0_onset_st(f: Features, a: int, b: int):
    """Pitch at the start of the vowel after a stop, in semitones relative to that vowel's own median f0."""
    v = f.f0[a:b]
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return None
    return float(12 * np.log2(np.median(v[:3]) / np.median(v)))


def compare_token(tok, ref_feat, ref_span, stu_feat, stu_span, pi, pj, D, scale, cfg: Config, ref_next=None, stu_next=None):
    """Returns dict(metrics=..., score=..., details=...). Spans are frame ranges [a,b)."""
    cls = ipa.classify(tok)
    ra, rb = ref_span
    sa, sb = stu_span
    m, d = {}, {}
    unmeasured = False

    sel = (pi >= ra) & (pi < rb)
    local = D[pi[sel], pj[sel]]
    m["spectral"] = _s(float(local.mean()), cfg.mfcc_tau)

    # waveform amplitude envelope (level-invariant: relative to each utterance's peak)
    er = ref_feat.energy_db[pi[sel]] - ref_feat.energy_db.max()
    es = stu_feat.energy_db[pj[sel]] - stu_feat.energy_db.max()
    m["envelope"] = _s(float(np.mean(np.abs(er - es))), 12.0)

    ratio = max(sb - sa, 1) / max(rb - ra, 1)
    m["duration"] = _s(abs(math.log(ratio)), cfg.duration_log_tau)
    d["duration_ratio"] = round(ratio, 2)

    if cls in ("vowel", "sonorant"):
        ca, cb = _central(ra, rb)
        da, db_ = _central(sa, sb)
        nasal = ipa.split_base(tok)[0] in ipa.NASALS           # nasal anti-resonances make LPC formants meaningless
        if nasal or ipa.split_base(tok)[0] == "l":              # nasals/laterals are voiced throughout: a silent closure is NOT a nasal
            vr = float(np.mean(ref_feat.voicing[ca:cb] > 0.5))
            vs = float(np.mean(stu_feat.voicing[da:db_] > 0.5))
            m["voiced"] = _s(max(0.0, 1.0 - (vs + 0.05) / (vr + 0.05)), 0.4, quad=True) if vr > 0.3 else 1.0
            d.update(ref_voiced=round(vr, 2), student_voiced=round(vs, 2))
        fr, fs_ = (None, None) if nasal else (_med(ref_feat.formants, ca, cb), _med(stu_feat.formants, da, db_))
        if not nasal and fs_ is None:                          # retry on the whole aligned span before giving up
            fs_ = _med(stu_feat.formants, sa, sb)
        if not nasal and fr is None:
            fr = _med(ref_feat.formants, ra, rb)
        if not nasal and cls == "vowel" and fs_ is None and fr is not None:
            unmeasured = True                                   # cannot verify the vowel: never pass it silently
            d["formants_unmeasurable"] = True
        if fr is not None and fs_ is not None:
            fs_n = fs_[:2] / scale
            dist = math.hypot(bark(fs_n[0]) - bark(fr[0]), bark(fs_n[1]) - bark(fr[1]))
            m["formant"] = _s(dist, cfg.formant_bark_tau, quad=True)
            d.update(ref_f1f2=[round(fr[0]), round(fr[1])], student_f1f2_normalised=[round(fs_n[0]), round(fs_n[1])],
                     student_f1f2_raw=[round(fs_[0]), round(fs_[1])], bark_distance=round(dist, 2))
            if cls == "vowel":
                d["sounds_like"] = nearest_vowel(*fs_n)
    else:
        cr, cs = noise_centroid(ref_feat, ra, rb), noise_centroid(stu_feat, sa, sb)
        if cr and cs:
            m["centroid"] = _s(abs(math.log2(cs / cr)), cfg.centroid_oct_tau, quad=True)
            d.update(ref_centroid_hz=round(cr), student_centroid_hz=round(cs))
        if cls == "stop" and ipa.unreleased(tok):
            res = {"token": tok, "class": cls, "score": None, "ok": True, "metrics": {}, "details": {
                "note": "unreleased coda stop: no burst to measure, not scored"},
                "student_frames": [int(sa), int(sb)], "ref_frames": [int(ra), int(rb)]}
            return res
        if cls == "stop":
            if ref_next and stu_next:
                fr_, fs2 = f0_onset_st(ref_feat, *ref_next), f0_onset_st(stu_feat, *stu_next)
                if fr_ is not None and fs2 is not None:
                    m["f0"] = _s(abs(fr_ - fs2), cfg.f0_tau_semitones, quad=True)
                    d.update(ref_f0_onset_st=round(fr_, 1), student_f0_onset_st=round(fs2, 1))
            vr, vs = vot_ms(ref_feat, ra, rb), vot_ms(stu_feat, sa, sb)
            if vr is not None and vs is not None:
                m["vot"] = _s(abs(vs - vr), cfg.vot_tau_ms, quad=True)
                d.update(ref_vot_ms=round(vr), student_vot_ms=round(vs))

    w = cfg.weights[cls]
    used = {k: v for k, v in w.items() if k in m}
    score = sum(w[k] * m[k] for k in used) / sum(used.values())
    crit = [m[k] for k in ("formant", "centroid", "vot", "voiced") if k in m]
    ok = (score >= cfg.pass_threshold * cfg.weakest_token_factor and (not crit or min(crit) >= cfg.critical_metric_floor)
          and not unmeasured)
    return {"token": tok, "class": cls, "score": round(score, 3), "ok": bool(ok), "metrics": {k: round(v, 3) for k, v in m.items()},
            "details": d, "student_frames": [int(sa), int(sb)], "ref_frames": [int(ra), int(rb)]}


def feedback(res, cfg: Config):
    """Plain-language hints from a token result."""
    tok, d, m = res["token"], res["details"], res["metrics"]
    if res["score"] is None:
        return []
    msgs = []
    if d.get("formants_unmeasurable"):
        msgs.append("could not measure this vowel clearly; please speak a little louder/longer and try again")
    if "ref_f1f2" in d and m.get("formant", 1) < 0.7:
        (r1, r2), (s1, s2) = d["ref_f1f2"], d["student_f1f2_normalised"]
        if s1 > r1 * 1.12:
            msgs.append("jaw/mouth too open (F1 high)")
        elif s1 < r1 * 0.88:
            msgs.append("jaw/mouth too closed (F1 low)")
        if s2 > r2 * 1.12:
            msgs.append("tongue too far forward / lips too spread (F2 high)")
        elif s2 < r2 * 0.88:
            msgs.append("tongue too far back or lips too rounded (F2 low)")
        if d.get("sounds_like") and d["sounds_like"] != ipa.canonical(tok):
            msgs.append(f"this sounded closer to /{d['sounds_like']}/")
    if "ref_vot_ms" in d and m.get("vot", 1) < 0.7:
        mn = ipa.manner(tok)
        diff = d["student_vot_ms"] - d["ref_vot_ms"]
        if diff < 0 and mn == "aspirated":
            msgs.append("add more breath/puff of air after the consonant")
        elif diff > 0 and mn in ("plain", "tense"):
            msgs.append("too much breath after the consonant; release it more tightly")
    if "ref_centroid_hz" in d and m.get("centroid", 1) < 0.6:
        hi = d["student_centroid_hz"] > d["ref_centroid_hz"]
        msgs.append("consonant sounds too sharp/high-pitched" if hi else "consonant sounds too dull/low")
    if "ref_f0_onset_st" in d and m.get("f0", 1) < 0.6:
        msgs.append("start the following vowel on a higher pitch (this consonant should be aspirated/tense)"
                    if d["ref_f0_onset_st"] > d["student_f0_onset_st"] else
                    "start the following vowel on a lower pitch (this consonant should be plain/lenis)")
    if m.get("voiced", 1) < 0.6:
        msgs.append("this sound should be voiced (hum it through your nose); it sounded like a silent stop")
    if m.get("duration", 1) < 0.6:
        msgs.append("sound is too long" if d["duration_ratio"] > 1 else "sound is too short")
    return msgs
