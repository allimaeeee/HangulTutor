"""Hangul -> IPA (surface pronunciation) for the tutor's syllables, words, phrases and sentences, in this project's notation.

Notation (Korean three-way contrast with standard IPA diacritics):
    lenis ㄱㄷㅂㅈ -> k t p tɕ     aspirated ㅋㅌㅍㅊ -> kʰ tʰ pʰ tɕʰ     tense ㄲㄸㅃㅉ -> k͈ t͈ p͈ t͈ɕ
    ㅅ -> s (ɕ before i/j)   ㅆ -> s͈ (ɕ͈)   ㅎ -> h   ㄹ -> ɾ (onset) / l (coda) / lː (geminate)
    coda stops are UNRELEASED: k̚ t̚ p̚

Pronunciation rules implemented (standard Korean orthography -> sound), applied inside a word:
    final-consonant neutralisation, compound finals (읽 -> ilk-, 값 -> kap̚), liaison/resyllabification (also across spaces),
    palatalisation (같이 -> katɕʰi), ㅎ aspiration (좋다 -> tɕotʰa, 못해 -> motʰe), ㅎ deletion (좋아 -> tɕoa), nasalisation
    (국물 -> kuŋmul), ㄹ -> ㄴ after non-liquid (심리 -> ɕimni), ㄴ/ㄹ lateralisation (신라 -> ɕilːa), tensification after
    obstruent codas (학교 -> hak̚k͈jo), ㅢ variants (희 -> hi, word-initial 의 -> ɰi).
NOT modelled: intervocalic voicing of lenis stops (the system's references treat [ɡ]=k etc.), tensification in verb/noun
morphology after ㄴ/ㅁ (신고 -> [ɕink͈o]), Sino-Korean ㄹ tensification (발달), ㅅ-insertion, vowel shortening, dialect,
phrase-level rules beyond liaison (a space blocks everything except liaison), and exceptions (의견란, 먹이다 ...).
"""

# ---- jamo tables (index = Unicode composition order)
_INITIAL = ["k", "k͈", "n", "t", "t͈", "ɾ", "m", "p", "p͈", "s", "s͈", "", "tɕ", "t͈ɕ", "tɕʰ", "kʰ", "tʰ", "pʰ", "h"]
_VOWEL = ["a", "ɛ", "ja", "jɛ", "ʌ", "e", "jʌ", "je", "o", "wa", "wɛ", "we", "jo", "u", "wʌ", "we", "wi", "ju", "ɯ", "ɰi", "i"]
# coda -> neutralised sound class before a consonant / at word end
_CODA = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "t", "t", "p", "l", "m", "p", "p", "t", "t",
         "ŋ", "t", "t", "k", "t", "p", "t"]
_CODA_IPA = {"": "", "k": "k̚", "t": "t̚", "p": "p̚", "n": "n", "l": "l", "m": "m", "ŋ": "ŋ"}
# liaison: final jamo -> (what STAYS as coda, what MOVES to the next onset). ㅎ is silent.
_LIAISON = {1: ("", "k"), 2: ("", "k͈"), 3: ("k", "s͈"), 4: ("", "n"), 5: ("n", "tɕ"), 6: ("", "n"), 7: ("", "t"), 8: ("", "ɾ"),
            9: ("l", "k"), 10: ("l", "m"), 11: ("l", "p"), 12: ("l", "s͈"), 13: ("l", "tʰ"), 14: ("l", "pʰ"), 15: ("", "ɾ"),
            16: ("", "m"), 17: ("", "p"), 18: ("p", "s͈"), 19: ("", "s"), 20: ("", "s͈"), 22: ("", "tɕ"), 23: ("", "tɕʰ"),
            24: ("", "kʰ"), 25: ("", "tʰ"), 26: ("", "pʰ"), 27: ("", "")}
_HFINAL = {6: "n", 15: "l", 27: ""}                         # codas ending in ㅎ -> remaining coda class
_ASP = {0: 15, 3: 16, 12: 14}                               # ㄱ ㄷ ㅈ -> ㅋ ㅌ ㅊ after ㅎ
_TENSE = {0: 1, 3: 4, 7: 8, 9: 10, 12: 13}                  # ㄱ ㄷ ㅂ ㅅ ㅈ -> ㄲ ㄸ ㅃ ㅆ ㅉ
_NASALISE = {"k": "ŋ", "t": "n", "p": "m"}
_ASP_OF = {"k": "kʰ", "t": "tʰ", "p": "pʰ"}
_PALATAL_TRIGGER = ("j", "i", "wi")


def is_hangul(s: str) -> bool:
    return any("가" <= c <= "힣" for c in s)


def decompose(ch: str):
    """-> (initial_idx, vowel_idx, final_idx) for a precomposed syllable."""
    n = ord(ch) - 0xAC00
    if not 0 <= n < 11172:
        raise ValueError(f"{ch!r} is not a Hangul syllable")
    return n // 588, (n % 588) // 28, n % 28


class _Syl:
    def __init__(self, ch, word_initial, after_space):
        i, v, f = decompose(ch)
        self.onset = _INITIAL[i]                    # IPA string, rewritten by the rules below
        self.i = i
        self.vowel = _VOWEL[v]
        self.v = v
        self.f = f
        self.coda = _CODA[f]                        # class: '', k t p n l m ŋ
        self.ch = ch
        self.word_initial = word_initial
        self.after_space = after_space
        self.has_h = f in (6, 15, 27)



def _palatal_fix(onset, vowel):
    """ㅅ before i/j -> ɕ; palatal onsets absorb a following glide (샤 = ɕa, 쟈 = tɕa)."""
    if onset in ("s", "s͈") and vowel.startswith(_PALATAL_TRIGGER):
        onset = "ɕ" if onset == "s" else "ɕ͈"
    if onset.startswith(("ɕ", "tɕ", "t͈ɕ")) and vowel.startswith("j") and len(vowel) > 1:
        vowel = vowel[1:]
    return onset, vowel


def _apply_rules(syls):
    for k in range(len(syls) - 1):
        a, b = syls[k], syls[k + 1]
        same_word = not b.after_space
        if b.i == 11 and a.f:                                          # --- liaison (also across spaces)
            if a.f == 21:                                              # ㅇ never moves
                continue
            stay, move = _LIAISON[a.f]
            if same_word and b.v == 20 and a.f in (7, 25, 13):         # palatalisation: ㄷ/ㅌ + 이
                move = "tɕ" if a.f == 7 else "tɕʰ"
            a.coda = stay
            b.onset = move
            a.f = 0
            continue
        if not same_word:
            continue
        c = a.coda
        if a.has_h:                                                    # --- ㅎ-final
            rest = _HFINAL[a.f]
            if b.i in _ASP:
                b.onset, a.coda = _INITIAL[_ASP[b.i]], rest
            elif b.i == 9:
                b.onset, a.coda = "s͈", rest
            elif b.i in (2, 6):                                        # 놓는 -> [nonnɯn]
                a.coda = "n"
            else:
                a.coda = rest or "t"
            continue
        if c in ("k", "t", "p") and b.i == 18:                         # --- stop + ㅎ -> aspirated
            b.onset = "tɕʰ" if a.f in (22, 23) else _ASP_OF[c]
            a.coda = ""
            continue
        if a.f == 9 and b.i == 0:                                      # 읽고 -> [ilk͈o]
            a.coda, b.onset = "l", "k͈"
            continue
        if c == "n" and b.i == 5 or c == "l" and b.i in (2, 5):        # 신라 / 칼날 / 달라 -> [l:]
            a.coda, b.onset = "", "lː"
            continue
        if b.i == 5 and c in ("k", "t", "p", "m", "ŋ"):                # ㄹ -> ㄴ after non-liquid (심리, 종로, 국립)
            b.onset = "n"
        if c in ("k", "t", "p") and (b.i in (2, 6) or b.onset == "n"):  # --- nasalisation 국물
            a.coda = _NASALISE[c]
            continue
        if c in ("k", "t", "p") and b.i in _TENSE and b.onset == _INITIAL[b.i]:   # --- tensification 학교
            b.onset = _INITIAL[_TENSE[b.i]]
    for k, s in enumerate(syls):                                       # --- vowel rules
        if s.v == 19 and (s.i != 11 or not s.word_initial):
            s.vowel = "i"


def pieces(text: str):
    """Like to_ipa, but returns [(syllable_or_None, ipa_piece)] in order: one entry per Hangul syllable (its surface IPA),
    and one per pass-through chunk (IPA text, space, punctuation) with None. ''.join(ipa) == to_ipa(text). Lets callers map
    IPA tokens back to the syllable they came from (used for rule-specific tutor feedback)."""
    out, run = [], []                           # run: syllables of the current uninterrupted Hangul stretch

    def flush():
        for s in run:
            onset, vowel = _palatal_fix(s.onset, s.vowel)
            if s.after_space and out:
                out.append((None, " "))
            out.append((s.ch, onset + vowel + _CODA_IPA[s.coda]))
        run.clear()

    new_word, after_space = True, False
    for ch in text:
        if "\uac00" <= ch <= "\ud7a3":
            run.append(_Syl(ch, new_word, after_space and bool(run)))
            new_word = after_space = False
        elif ch == " ":
            if run:
                after_space = True
            else:
                out.append((None, " "))
            new_word = True
        else:                                   # IPA or punctuation: ends the Hangul stretch
            _apply_rules(run); flush()
            out.append((None, ch))
            new_word, after_space = True, False
    _apply_rules(run); flush()
    return out


def to_ipa(text: str) -> str:
    """Hangul word/phrase/sentence -> IPA. Spaces are kept (the tokenizer ignores them); non-Hangul characters pass through,
    so mixed input like "카 ta" works. Rules apply inside a word; liaison also crosses spaces."""
    return "".join(p for _, p in pieces(text))
