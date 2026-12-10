"""Checks on ctat/hangul_tutor.nools.

Two kinds of breakage this guards against:
  * structural - the model drifting back off CTAT's JavaScript Model Tracer conventions
    (predictSAI instead of checkSAI, no bootstrap, redefining CTAT's built-in types);
  * data - the Junction facts the bootstrap asserts disagreeing with the words they claim
    to describe, which is how 일년 ended up matching no rule at all.
"""
import re
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "ctat" / "hangul_tutor.nools"
SRC = MODEL.read_text(encoding="utf-8")

INI = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
MED = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
FIN = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
R2B = {"의견란", "생산량", "결단력"}


def syllables(word):
    out = []
    for ch in word:
        c = ord(ch) - 0xAC00
        assert 0 <= c < 11172, f"{ch!r} in {word!r} is not a hangul syllable"
        out.append((INI[c // 588], MED[(c % 588) // 28], FIN[c % 28]))
    return out


def junctions_in_model():
    pat = re.compile(
        r'assert\(new Junction\("([^"]+)",\s*"([^"]+)",\s*"([^"]*)",\s*"([^"]+)",\s*'
        r'(true|false),\s*(true|false),\s*"([^"]*)"\)\)'
    )
    return [
        dict(word=m[1], selection=m[2], prev_final=m[3], next_initial=m[4],
             between_vowels=m[5] == "true", exception=m[6] == "true", target_vowel=m[7])
        for m in pat.finditer(SRC)
    ]


# ---------------------------------------------------------------- structure
def test_follows_ctat_model_tracer_conventions():
    assert 'import("types.nools")' in SRC, "must import the shared types file"
    assert re.search(r"^rule bootstrap\b", SRC, re.M), "needs a bootstrap rule to seed working memory"
    assert "halt()" in SRC, "bootstrap must end with halt()"
    assert "global skill_definitions" in SRC, "KCs come from skill_definitions in a nools tutor"


def test_uses_checksai_not_predictsai():
    # predictSAI does not exist in CTAT; only the explanatory comment may mention it.
    calls = re.findall(r"^(?!\s*(?://|\*)).*\bpredictSAI\(", SRC, re.M)
    assert calls == [], f"predictSAI is not a CTAT function: {calls}"
    assert SRC.count("checkSAI(") >= 10


def test_does_not_redefine_ctat_builtin_types():
    for builtin in ("StudentValues", "TPA", "Hint"):
        assert not re.search(rf"^\s*define\s+{builtin}\b", SRC, re.M), \
            f"{builtin} is supplied by CTAT; defining it here shadows the built-in"


def test_every_rule_that_predicts_an_action_is_declared_or_buggy():
    rules = set(re.findall(r"^rule\s+(\w+)", SRC, re.M)) - {"bootstrap", "CheckPrecedingSound"}
    declared = set(re.findall(r'ruleName:\s*"(\w+)"', SRC))
    buggy = {m for m in rules if re.search(rf"rule {m} \{{.*?checkSAI\([^;]*?,\s*null,\s*true\)", SRC, re.S)}
    undeclared = rules - declared - buggy
    assert not undeclared, f"rules with no KC and not marked buggy: {sorted(undeclared)}"


# ---------------------------------------------------------------- seeded data
def test_junctions_are_seeded():
    js = junctions_in_model()
    assert len(js) >= 8, "bootstrap should seed the CTA word list"
    assert [j["selection"] for j in js] == [f"word{i+1}" for i in range(len(js))]


def test_seeded_facts_match_the_words_they_describe():
    for j in junctions_in_model():
        syl = syllables(j["word"])
        idx = next((i for i in range(len(syl) - 1) if syl[i + 1][0] in ("ㄹ", "ㅇ")), 0)
        assert j["prev_final"] == syl[idx][2], f"{j['word']}: prevFinal"
        assert j["next_initial"] == syl[idx + 1][0], f"{j['word']}: nextInitial"
        assert j["between_vowels"] == (j["next_initial"] == "ㄹ" and j["prev_final"] == ""), \
            f"{j['word']}: betweenVowels"
        assert j["exception"] == (j["word"] in R2B), f"{j['word']}: exception"


def test_every_seeded_word_can_trigger_a_target_rule():
    """The 일년 regression: ㄹ before ㄴ is the same lateralization and must not fall through."""
    for j in junctions_in_model():
        pf, ni = j["prev_final"], j["next_initial"]
        lateral_pair = (ni == "ㄹ" and pf in ("ㄴ", "ㄹ")) or (pf == "ㄹ" and ni == "ㄴ")
        nasalizing = ni == "ㄹ" and pf in ("ㅁ", "ㅇ", "ㄱ", "ㅂ")
        covered = (
            j["exception"]                              # R2b
            or lateral_pair                             # R1
            or nasalizing                               # R2
            or (ni == "ㅇ" and pf != "")                 # R3
            or j["between_vowels"]                      # R7
        )
        assert covered, f"{j['word']} ({pf or 'none'}+{ni}) triggers no target rule"


def test_r1_covers_both_orders():
    cond = re.search(r"rule R1 \{(.*?)\n\}", SRC, re.S).group(1)
    assert 'j.prevFinal == "ㄹ" && j.nextInitial == "ㄴ"' in cond, \
        "R1 must also cover ㄹ followed by ㄴ (일년)"


# ---------------------------------------------------------------- interface pairing
def test_interface_exposes_one_component_per_junction():
    """The model's selections are wordN; an interface without them can match nothing."""
    page = (MODEL.parent / "hangul_junctions.html").read_text(encoding="utf-8")
    on_page = set(re.findall(r'id="(word\d+)"', page))
    in_model = {j["selection"] for j in junctions_in_model()}
    assert in_model <= on_page, f"model expects components the page lacks: {sorted(in_model - on_page)}"
    for cls in ("CTATHintButton", "CTATHintWindow", "CTATDoneButton", "CTATSkillWindow"):
        assert cls in page, f"interface needs a {cls}"
    assert "ctatloader.js" in page, "without ctatloader.js the comm shell is never created"


def test_interface_loads_the_nools_engine():
    """ctat.min.js alone leaves a model-tracing tutor on "Loading..." forever."""
    page = (MODEL.parent / "hangul_junctions.html").read_text(encoding="utf-8")
    assert "nools.js" in page, "a nools tutor needs the engine in the page"
    channels = set(re.findall(r"cdn\.ctat\.cs\.cmu\.edu/releases/([^/]+)/", page))
    assert channels == {"lab"}, f"CTAT scripts must come from one channel, got {sorted(channels)}"
