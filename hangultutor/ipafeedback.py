"""Original IPA-based feedback wording (kept for reference / for IPA-literate users).

The student-facing feedback now lives in compare.py (Hangul letters + plain-language cues). This module keeps the
earlier version unchanged: `feedback` gives the per-token hints and `word_feedback` the "/token/: hint" lines that
pipeline.py used to put in each word's "feedback" list.
"""
from . import ipa
from .config import Config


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


def word_feedback(tokens):
    """Old word-level list: one '/<ipa token>/: <hint>' line per hint."""
    return [f"/{t['token']}/: {m}" for t in tokens for m in t["feedback"]]
