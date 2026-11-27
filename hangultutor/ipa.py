"""IPA tokenising + the Korean phoneme inventory used by the tutor."""
import re
import unicodedata

from . import hangul

VOWELS = {"a", "ʌ", "o", "u", "ɯ", "i", "e", "ɛ", "ɐ", "ə", "ɨ", "ø", "y"}
GLIDES = {"j", "w", "ɰ"}
NASALS = {"m", "n", "ŋ"}
LIQUIDS = {"ɾ", "l", "ɭ", "r"}
STOPS = {"p", "t", "k", "b", "d", "g", "ɡ"}
AFFRICATES = {"tɕ", "dʑ", "ts"}
FRICATIVES = {"s", "h", "ɕ", "x", "ç"}

# Normalise common alternates so lookups hit one canonical key.
ALIASES = {"ɡ": "g", "ɨ": "ɯ", "ə": "ʌ", "ɐ": "a", "tɕ": "tɕ", "dʑ": "tɕ", "ɭ": "l", "r": "ɾ",
           "b": "p", "d": "t", "g": "k"}

_MODS = "ʰʲʷː͈ˀ˭̥̬̚ˑ"
_TOKEN_RE = re.compile(r"((?:t|d)͈?(?:ɕ|ʑ|s)|.)([" + _MODS + r"]*)")


def tokenize(ipa: str) -> list[str]:
    """'/kʰa/' -> ['kʰ','a'];  'tɕ͈ʌ' -> ['t͈ɕ','ʌ'];  'a.ɾɯm' -> ['a','ɾ','ɯ','m']."""
    s = unicodedata.normalize("NFC", ipa)
    if hangul.is_hangul(s):                                  # the tutor may send Hangul instead of IPA
        s = hangul.to_ipa(s)
    s = re.sub(r"[\s/\[\]|.,;:!?\-\u0361\u035c]", "", s)   # spaces, slashes, brackets, punctuation, syllable dots, tie bars
    s = s.replace("ɕ͈", "͈ɕ")                               # normalise tense marker to follow the stop
    out = []
    for m in _TOKEN_RE.finditer(s):
        base, mods = m.group(1), m.group(2)
        if base in _MODS:                                    # stray modifier: attach to previous
            if out:
                out[-1] += base + mods
            continue
        out.append(base + mods)
    return out


def split_base(tok: str):
    """-> (base_symbol, set_of_modifiers). base is 'tɕ' for affricates."""
    mods = {c for c in tok if c in _MODS}
    base = "".join(c for c in tok if c not in _MODS)
    if len(base) == 2 and base[0] in "td" and base[1] in "ɕʑs":
        base = "tɕ" if base[1] != "s" else "ts"
    return base, mods


def classify(tok: str) -> str:
    """vowel | sonorant (glide/nasal/liquid) | stop (incl. affricates) | fricative"""
    base, _ = split_base(tok)
    if base in VOWELS:
        return "vowel"
    if base in GLIDES or base in NASALS or base in LIQUIDS:
        return "sonorant"
    if base in STOPS or base in AFFRICATES:
        return "stop"
    if base in FRICATIVES:
        return "fricative"
    raise ValueError(f"Unknown IPA symbol {tok!r}")


def unreleased(tok: str) -> bool:
    """Coda stops (k̚ t̚ p̚) have no burst/aspiration to measure."""
    return "̚" in split_base(tok)[1]


def manner(tok: str) -> str:
    """For stops/affricates/fricatives: 'plain' | 'aspirated' | 'tense'."""
    _, mods = split_base(tok)
    if "ʰ" in mods:
        return "aspirated"
    if "͈" in mods:
        return "tense"
    return "plain"


def canonical(tok: str) -> str:
    """Key used for store lookup: aliases applied, modifiers kept."""
    base, mods = split_base(tok)
    base = ALIASES.get(base, base)
    ordered = "".join(c for c in _MODS if c in mods)
    if base == "tɕ" and "͈" in mods:
        return "t͈ɕ" + ordered.replace("͈", "")
    return base + ordered


# Seed vowel targets (adult male, Hz): APPROXIMATE placeholders drawn from the general
# Seoul-Korean literature (see ARCHITECTURE.md). Replace with measurements from your recordings.
SEED_VOWEL_FORMANTS = {
    "i": (290, 2250, 3000), "e": (450, 2000, 2700), "ɛ": (500, 1950, 2700),
    "a": (780, 1300, 2600), "ʌ": (580, 1000, 2600), "o": (400, 850, 2500),
    "u": (330, 900, 2400), "ɯ": (400, 1350, 2400),
}
SEED_SONORANT_FORMANTS = {
    "m": (250, 1000, 2200), "n": (250, 1500, 2500), "ŋ": (250, 1200, 2300),
    "ɾ": (400, 1400, 2500), "l": (380, 1300, 2600), "j": (290, 2250, 3000), "w": (330, 900, 2400), "ɰ": (400, 1350, 2400),
}

# Human-readable inventory for the tutor UI / docs.
KOREAN_INVENTORY = {
    "vowels": ["a", "ʌ", "o", "u", "ɯ", "i", "e", "ɛ"],
    "glides": ["j", "w", "ɰ"],
    "stops": ["p", "pʰ", "p͈", "t", "tʰ", "t͈", "k", "kʰ", "k͈"],
    "affricates": ["tɕ", "tɕʰ", "t͈ɕ"],
    "fricatives": ["s", "s͈", "h"],
    "sonorants": ["m", "n", "ŋ", "ɾ"],
}
