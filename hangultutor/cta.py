"""CTA-driven tutor feedback: diagnose WHICH layer a learner failed at, then respond to that specific bug.

Layers / knowledge components (KCs), from the cognitive task analysis:
    letters      confusable letters (English-anchor mismatch / visual confusion: ㅊ read as "J", ㅍ as "M")
    vowels       vowel substitution (ㅓ -> ㅗ/ㅏ)
    vowel_combos vowel combinations (워 read as 와, 원 as 완)
    R1           ㄴ+ㄹ / ㄹ+ㄴ / ㄹ+ㄹ -> both [l]            (신라, 편리, 연락)
    R2           ㄹ after ㅁ ㅇ ㄱ ㅂ -> [n]                     (심리, 종로, 국립)
    R3           final consonant + silent ㅇ -> final moves over (음악, 한국어)
    R7           ㄹ between vowels is a light tap, not English /ɹ/
    rechunk      each syllable decoded but the word never re-read as one chunk

Tutor responses follow the CTA table:
    letters      contrasting cases of look-alike letters, with audio            -> drill "contrast"
    rules        FIRST a cue that does not name the rule ("look at the sound before ㄹ"), THEN (next attempt) the explanation,
                 and interleaved R1/R2 contrast pairs                         -> drill "contrast"
    vowels       audio contrast + mouth-position cue (compare.VOWEL_CUE)
    ㄹ tap       "a quick tap, not the English r"
    rechunk      a second whole-word read at speed, then timed practice        -> drill "reread"

What the acoustics can and cannot tell us: a failed token in a rule environment means the rule sound was not produced, but
the pipeline cannot tell a MISSED rule (said as spelled) from an OVER-APPLIED R2 (ㄴ+ㄹ said [n]); the error log therefore lists
both as `bug_candidates`, and the hint (look at the sound before ㄹ, then the deciding step) is the same for both.

Which of these the audio can actually verify: vowels, vowel combinations, look-alike consonants and the [l] of R1 (it has
formants). The [n] of R2, the moved onset of R3 when it is a nasal/tap, and ㄹ-tap vs [n] are NOT separable by the current
metrics (nasal formants are skipped on purpose; token length comes from the DTW alignment). So every word also reports
`rule_environments` with `verifiable: false` for those, and the tutor can show the cue BEFORE the attempt instead of waiting for
an error it cannot hear.

Public entry point: tutor_feedback(target, tokens, timing, passed, hint_level)
    -> {"feedback", "diagnosis", "drills", "rule_environments", "passed"}   ("passed" is False if a rule/combination error was found)
"""
from . import compare, hangul, ipa

# ---------------------------------------------------------------- tables
_INIT_JAMO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_VOWEL_JAMO = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
# final (jongseong) index -> initial index of the same letter, for single-letter finals
_FINAL_TO_INIT = {1: 0, 2: 1, 4: 2, 7: 3, 8: 5, 16: 6, 17: 7, 19: 9, 20: 10, 21: 11, 22: 12, 23: 14, 24: 15, 25: 16, 26: 17, 27: 18}
_IPA_VOWEL_IDX = {"a": 0, "ɛ": 1, "ʌ": 4, "e": 5, "o": 8, "u": 13, "ɯ": 18, "i": 20}
# vowel combinations a learner reads as their glide-less / look-alike partner: ㅝ<->ㅘ, ㅕ<->ㅑ, ㅠ<->ㅛ
_COMBO_PARTNER = {14: 9, 9: 14, 6: 2, 2: 6, 17: 12, 12: 17}
# look-alike letters (initial index -> the letter it is mistaken for). Contrast syllables are built with ㅏ: 차/자, 파/마 ...
_LOOKALIKE = {14: 12, 12: 14, 17: 6, 6: 17, 16: 3, 3: 16, 7: 6}
# interleaved rule contrasts (CTA): R1 vs R2 pairs, so the learner has to decide from the sound before ㄹ
R1_WORDS, R2_WORDS = ["연락", "편리", "신라"], ["종로", "심리", "국립"]

RECHUNK_RATIO = 1.4          # word spoken >=1.4x longer than the reference: syllables read one by one
MAX_ISSUES = 2


def _syl(i, v, f=0):
    return chr(0xAC00 + (i * 21 + v) * 28 + f)


def _final_letter(f):
    j = _FINAL_TO_INIT.get(f)
    return _INIT_JAMO[j] if j is not None else None


# ---------------------------------------------------------------- token <-> syllable map
def _syllables(target, tokens):
    """-> [{ch,i,v,f,tok:[token indices]}] for the Hangul syllables of `target`, or None if the target has no Hangul or the
    token count does not line up (then only token-level diagnosis is possible)."""
    if not hangul.is_hangul(target):
        return None
    out, k = [], 0
    for ch, piece in hangul.pieces(target):
        n = len(ipa.tokenize(piece))
        if ch is not None:
            i, v, f = hangul.decompose(ch)
            out.append({"ch": ch, "i": i, "v": v, "f": f, "tok": list(range(k, k + n))})
        k += n
    return out if k == len(tokens) else None


def _rule_pairs(sy):
    """Adjacent syllable pairs whose junction triggers R1/R2/R3 -> [(rule, a_index, b_index)]. Uses the same environments
    as hangul._apply_rules, so what the tutor teaches matches how the target was generated."""
    found = []
    for k in range(len(sy) - 1):
        a, b = sy[k], sy[k + 1]
        if b["i"] == 11 and a["f"] and a["f"] not in (21, 27):                       # R3 (liaison)
            found.append(("R3", k, k + 1))
            continue
        if a["f"] in (6, 15, 27) or hangul._CODA[a["f"]] == "":                       # ㅎ-finals / no final: other rules
            continue
        c = hangul._CODA[a["f"]]
        if (c == "n" and b["i"] == 5) or (c == "l" and b["i"] in (2, 5)):             # R1
            found.append(("R1", k, k + 1))
        elif b["i"] == 5 and c in ("k", "t", "p", "m", "ŋ"):                         # R2
            found.append(("R2", k, k + 1))
    return found


def _respell(rule, a, b):
    """Spell the two syllables the way they are SAID (심리 -> 심니), or None if there is no simple respelling."""
    if rule == "R1":
        return _syl(a["i"], a["v"], 8) + _syl(b["i"], b["v"], b["f"]) if a["f"] in (4, 8) else None
    if rule == "R2":
        return _syl(a["i"], a["v"], a["f"]) + _syl(2, b["v"], b["f"])
    if rule == "R3" and a["f"] in _FINAL_TO_INIT:
        return _syl(a["i"], a["v"], 0) + _syl(_FINAL_TO_INIT[a["f"]], b["v"], b["f"])
    return None


# ---------------------------------------------------------------- messages
def _rule_message(rule, a, b, level):
    pair = a["ch"] + b["ch"]
    said = _respell(rule, a, b)
    if level <= 1:                                   # cue WITHOUT naming the rule, then the learner tries again
        if rule == "R3":
            return (f"Look at {b['ch']}: it starts with a silent ㅇ. Listen to the example: where does the last sound of "
                    f"{a['ch']} end up?")
        return f"Look at the sound before ㄹ in {pair}. Listen to the example: does ㄹ sound the way it is spelled?"
    tail = f" ({pair} is said like {said})" if said else ""
    if rule == "R1":
        return (f"When ㄴ and ㄹ sit next to each other, both are said as an 'l' sound{tail}. "
                f"Check the sound before ㄹ: if it is ㄴ or ㄹ, say 'l'.")
    if rule == "R2":
        fin = _final_letter(a["f"]) or "that final"
        return (f"After {fin}, ㄹ is said as an 'n' sound{tail}. Check the sound before ㄹ: after ㅁ, ㅇ, ㄱ or ㅂ say 'n'; "
                f"after ㄴ or ㄹ say 'l'.")
    return (f"When a syllable ends in a consonant and the next one starts with silent ㅇ, the final sound moves over to the "
            f"next syllable{tail}.")


def _flap_message():
    return ("ㄹ between vowels is a light tap: touch the tip of your tongue once, quickly, to the ridge behind your upper teeth, "
            "like the middle of 'butter' or 'ladder'. It is a flap, not the English 'r'.")


def _combo_message(s, nucleus_jamo, cue, partner):
    me = s["ch"]
    msg = f"{me} is a combination: a glide, then {nucleus_jamo}. Listen to {me} and {partner} one after the other and compare."
    if cue:
        msg += f" For the vowel in {me}, {cue}."
    return msg


# ---------------------------------------------------------------- drills
def _contrast(kind, items):
    """items: [{"text": Hangul, "note": ...}]. The front end plays each via GET /reference?ipa=<text>."""
    return {"kind": "contrast", "type": kind, "items": items}


def _rule_drill(rule, target):
    """R1/R2 are taught as an interleaved pair so the learner must decide from the sound before ㄹ."""
    if rule not in ("R1", "R2"):
        return None
    r1 = next(w for w in R1_WORDS if w != target)
    r2 = next(w for w in R2_WORDS if w != target)
    return _contrast("rule", [{"text": r1, "note": "ㄴ/ㄹ next to ㄹ: say 'l'"},
                              {"text": r2, "note": "ㄹ after ㅁ ㅇ ㄱ ㅂ: say 'n'"}])


# ---------------------------------------------------------------- main
def tutor_feedback(target, tokens, timing=None, passed=False, hint_level=1):
    """target: the item as sent by the tutor (Hangul, IPA or mixed). tokens: per-token results from compare_token.
    hint_level: 1 on the first attempt at this item; >=2 once the learner failed it before (explains the rule).
    -> {"feedback": [str], "diagnosis": [dict], "drills": [dict]}"""
    timing = timing or {}
    level = max(1, int(hint_level or 1))
    sy = _syllables(target, tokens)
    n_tok = len(tokens)
    sy_of = {}                                       # token index -> syllable index
    for si, s in enumerate(sy or []):
        for t in s["tok"]:
            sy_of[t] = si
    failed = [k for k, t in enumerate(tokens) if t["score"] is not None and not t["ok"]]
    # ㄹ/[l] has formants: a marginal one in a rule environment counts as an error even though the token "passed"
    shaky = {k for k, t in enumerate(tokens) if t["score"] is not None and t["metrics"].get("formant", 1) < 0.7}
    findings = []                                    # (priority, message, diagnosis, drill|None, covered token indices)
    covered = set()

    def add(prio, msg, diag, drill, cover):
        findings.append((prio, msg, diag, drill, set(cover)))
        covered.update(cover)

    rules = _rule_pairs(sy) if sy else []
    envs = []
    for rule, ka, kb in rules:
        first = sy[kb]["tok"][0]
        base = ipa.split_base(tokens[first]["token"])[0]
        envs.append({"kc": rule, "syllables": sy[ka]["ch"] + sy[kb]["ch"],
                     "verifiable": ipa.classify(tokens[first]["token"]) != "sonorant" or base == "l"})
    if sy:
        # --- rules: a failed token at the first sound of the syllable that carries the rule
        for rule, ka, kb in rules:
            a, b = sy[ka], sy[kb]
            hit = [t for t in b["tok"][:1] if t in failed or (rule == "R1" and t in shaky)]
            if not hit:
                continue
            cands = ["missed_rule"] + (["over_applied_R2"] if rule == "R1" else [])
            add(0, _rule_message(rule, a, b, level),
                {"kc": rule, "layer": "rules", "error_type": "missed_or_overapplied_rule", "bug_candidates": cands,
                 "syllables": a["ch"] + b["ch"], "hint_level": level,
                 "response": "cue" if level <= 1 else "explain", "tokens": hit},
                _rule_drill(rule, target), hit)
        # --- vowel combinations: a failed glide/vowel in 워/와, 원/완 ...
        for s in sy:
            if s["v"] not in _COMBO_PARTNER:
                continue
            hit = [t for t in s["tok"] if t in failed and t not in covered and tokens[t]["class"] in ("vowel", "sonorant")
                   and ipa.classify(tokens[t]["token"]) != "stop"
                   and (ipa.split_base(tokens[t]["token"])[0] in ipa.VOWELS | ipa.GLIDES)]
            if not hit:
                continue
            partner = _syl(s["i"], _COMBO_PARTNER[s["v"]], s["f"])
            nuc = next((tokens[t]["token"] for t in s["tok"] if ipa.classify(tokens[t]["token"]) == "vowel"), "")
            nuc = ipa.canonical(nuc) if nuc else ""
            add(2, _combo_message(s, compare.JAMO.get(nuc, "the vowel"), compare.VOWEL_CUE.get(nuc), partner),
                {"kc": "vowel_combos", "layer": "letters", "error_type": "vowel_combination", "syllables": s["ch"],
                 "hint_level": level, "response": "contrast", "tokens": hit},
                _contrast("vowel_combination", [{"text": s["ch"], "note": "target"}, {"text": partner, "note": "often confused"}]),
                hit)
    passed = passed and not findings                 # a wrong rule sound or vowel combination means the word did not pass
    if not passed:
        # --- ㄹ as English /ɹ/: a failed ㄹ tap that no rule explains
        for k in failed:
            if k in covered or ipa.split_base(tokens[k]["token"])[0] != "ɾ":
                continue
            add(4, _flap_message(),
                {"kc": "R7", "layer": "rules", "error_type": "vowel_or_l_substitution", "bug_candidates": ["l_as_English_r"],
                 "hint_level": level, "response": "cue", "tokens": [k], "syllables": sy[sy_of[k]]["ch"] if k in sy_of else None},
                None, [k])
        # --- vowel substitution (ㅓ -> ㅗ/ㅏ): generic acoustic hint already carries the mouth-position cue; add the contrast
        for k in failed:
            if k in covered:
                continue
            t = tokens[k]
            sl = t["details"].get("sounds_like")
            if t["class"] == "vowel" and sl and sl != ipa.canonical(t["token"]):
                tv, sv = _IPA_VOWEL_IDX.get(ipa.canonical(t["token"])), _IPA_VOWEL_IDX.get(sl)
                drill = _contrast("vowel", [{"text": _syl(11, tv), "note": "target"}, {"text": _syl(11, sv), "note": "what you said"}]) \
                    if tv is not None and sv is not None else None
                findings.append((None, None, {"kc": "vowels", "layer": "letters", "error_type": "vowel_or_l_substitution",
                                               "target_vowel": ipa.canonical(t["token"]), "heard_as": sl,
                                               "syllables": sy[sy_of[k]]["ch"] if k in sy_of else None,
                                               "hint_level": level, "response": "contrast+cue", "tokens": [k]},
                                 drill, set()))
        # --- look-alike letters: the consonant failed and has a visually confusable partner
        for k in failed:
            if k in covered:
                continue
            si = sy_of.get(k)
            if si is None or k != sy[si]["tok"][0] or sy[si]["i"] not in _LOOKALIKE:
                continue
            s = sy[si]
            other = _LOOKALIKE[s["i"]]
            mine, theirs = _syl(s["i"], 0), _syl(other, 0)
            L, O = _INIT_JAMO[s["i"]], _INIT_JAMO[other]
            findings.append((3, f"{L} and {O} look alike but sound different. Listen to {mine} and {theirs} one after the other "
                                f"and compare them.",
                             {"kc": "letters", "layer": "letters", "error_type": "english_anchor_mismatch",
                              "letter": L, "confused_with": O, "hint_level": level, "response": "contrast",
                              "tokens": [k], "syllables": s["ch"]},
                             _contrast("letters", [{"text": mine, "note": L},
                                                   {"text": theirs, "note": f"{O} looks similar but sounds different"}]),
                             set()))

    # --- re-chunking: every syllable was decoded, but the word was not said as one smooth chunk
    n_syl = len(sy) if sy else 0
    ref_ms, sp_ms = timing.get("reference_ms"), timing.get("speech_ms")
    choppy = n_syl >= 2 and ref_ms and sp_ms and (sp_ms / ref_ms >= RECHUNK_RATIO or (timing.get("pauses") or {}).get("count", 0) > 0)
    rechunk = None
    if choppy:
        word = target.strip()
        rechunk = ({"kc": "rechunk", "layer": "chunking", "error_type": "no_rechunking", "hint_level": level,
                    "response": "reread_at_speed", "speech_ms": sp_ms, "reference_ms": ref_ms},
                   {"kind": "reread", "text": word, "timed": True, "target_ms": ref_ms})

    # --- assemble: what was right -> top issues -> retry prompt (same shape as compare.word_feedback)
    diagnosis = [f[2] for f in findings]
    drills = [f[3] for f in findings if f[3]]
    out, msgs = [], []
    if not passed:
        generic = []
        for k, t in enumerate(tokens):
            if k in covered:
                continue
            generic += compare._issues(t, compare._where(k, n_tok))
        rule_msgs = [(p, m) for p, m, _, _, _ in findings if m]
        allm = sorted(rule_msgs + generic, key=lambda p: p[0])
        right = [compare._name(t["token"]) for k, t in enumerate(tokens)
                 if t["ok"] and t["score"] is not None and k not in covered and not compare._issues(t)]
        right = [r for r in right if r != "this sound"]
        if right:
            out.append(compare.good_line(right))
        msgs = [m for _, m in allm[:MAX_ISSUES]]
        out += msgs
    if rechunk:
        diagnosis.append(rechunk[0])
        drills.append(rechunk[1])
        out.append(f"You read each syllable separately. Now say {rechunk[1]['text']} again as one smooth word, at normal speed.")
    if not passed:
        out.append("Listen to the example again, then try once more.")
    return {"feedback": out, "diagnosis": diagnosis, "drills": drills, "rule_environments": envs, "passed": passed}
