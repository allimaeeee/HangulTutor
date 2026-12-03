"""CTA-driven tutor feedback: layer diagnosis, staged rule hints, contrast drills, re-chunking."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hangultutor import cta, hangul, ipa
from test_pipeline import Level3, analyze


def tok(token, ok=True, **details):
    cls = ipa.classify(token)
    return {"token": token, "class": cls, "score": 0.9 if ok else 0.4, "ok": ok, "metrics": {}, "details": details}


class Structure(unittest.TestCase):
    def test_pieces_join_to_to_ipa(self):
        for t in ("심리", "편리 신라", "카 ta", "음악이 좋아요"):
            self.assertEqual("".join(p for _, p in hangul.pieces(t)), hangul.to_ipa(t))

    def test_rule_environments(self):
        def rules(word):
            sy = cta._syllables(word, ipa.tokenize(word))
            return [(r, sy[a]["ch"] + sy[b]["ch"]) for r, a, b in cta._rule_pairs(sy)]
        self.assertEqual(rules("심리"), [("R2", "심리")])
        self.assertEqual(rules("종로"), [("R2", "종로")])
        self.assertEqual(rules("편리"), [("R1", "편리")])
        self.assertEqual(rules("신라"), [("R1", "신라")])
        self.assertEqual(rules("일년"), [("R1", "일년")])
        self.assertEqual(rules("음악"), [("R3", "음악")])
        self.assertEqual(rules("가방"), [])

    def test_respelling(self):
        sy = cta._syllables("심리", ipa.tokenize("심리"))
        self.assertEqual(cta._respell("R2", sy[0], sy[1]), "심니")
        sy = cta._syllables("편리", ipa.tokenize("편리"))
        self.assertEqual(cta._respell("R1", sy[0], sy[1]), "펼리")
        sy = cta._syllables("음악", ipa.tokenize("음악"))
        self.assertEqual(cta._respell("R3", sy[0], sy[1]), "으막")


class Responses(unittest.TestCase):
    def test_letters_get_contrasting_cases(self):
        r = cta.tutor_feedback("차", [tok("tɕʰ", ok=False), tok("a")], {}, False)
        self.assertEqual(r["diagnosis"][0]["error_type"], "english_anchor_mismatch")
        self.assertEqual([i["text"] for i in r["drills"][0]["items"]], ["차", "자"])
        self.assertTrue(any("ㅊ and ㅈ look alike" in f for f in r["feedback"]))

    def test_flap_cue(self):
        r = cta.tutor_feedback("아리", [tok("a"), tok("ɾ", ok=False, duration_ratio=1.8), tok("i")], {}, False)
        self.assertEqual(r["diagnosis"][0]["kc"], "R7")
        self.assertTrue(any("flap, not the English 'r'" in f for f in r["feedback"]))

    def test_vowel_substitution_keeps_mouth_cue_and_adds_contrast(self):
        r = cta.tutor_feedback("어", [tok("ʌ", ok=False, sounds_like="a")], {}, False)
        self.assertEqual([i["text"] for i in r["drills"][0]["items"]], ["어", "아"])
        self.assertEqual(r["diagnosis"][0]["kc"], "vowels")

    def test_rechunking_prompts_whole_word_reread(self):
        toks = [tok("tɕ"), tok("a"), tok("ɾ"), tok("i")]
        r = cta.tutor_feedback("자리", toks, {"speech_ms": 1500, "reference_ms": 800, "pauses": {"count": 0}}, True)
        self.assertEqual(r["diagnosis"][0]["kc"], "rechunk")
        self.assertEqual(r["drills"][0], {"kind": "reread", "text": "자리", "timed": True, "target_ms": 800})
        fast = cta.tutor_feedback("자리", toks, {"speech_ms": 850, "reference_ms": 800, "pauses": {"count": 0}}, True)
        self.assertEqual(fast["feedback"], [])

    def test_verifiable_flags(self):
        r = cta.tutor_feedback("심리", [tok("ɕ"), tok("i"), tok("m"), tok("n"), tok("i")], {}, True)
        self.assertEqual(r["rule_environments"], [{"kc": "R2", "syllables": "심리", "verifiable": False}])
        r = cta.tutor_feedback("편리", [tok("pʰ"), tok("j"), tok("ʌ"), tok("lː"), tok("i")], {}, True)
        self.assertTrue(r["rule_environments"][0]["verifiable"])


class EndToEnd(unittest.TestCase):
    def run_(self, target, said, level=1):
        return analyze(Level3.say(said), [target], include_visuals=False, hint_level=level)["words"][0]

    def test_correct_word_has_no_feedback(self):
        w = self.run_("편리", hangul.to_ipa("편리"))
        self.assertTrue(w["passed"])
        self.assertEqual((w["feedback"], w["diagnosis"]), ([], []))
        self.assertEqual(w["rule_environments"][0]["kc"], "R1")

    def test_r1_over_applied_r2_cue_then_explanation(self):
        said = "pʰjʌnni"                                   # 편리 said [편니]
        w1, w2 = self.run_("편리", said, 1), self.run_("편리", said, 2)
        for w in (w1, w2):
            self.assertFalse(w["passed"])
            d = next(d for d in w["diagnosis"] if d["kc"] == "R1")
            self.assertEqual(d["bug_candidates"], ["missed_rule", "over_applied_R2"])
        t1 = " ".join(w1["feedback"])
        self.assertIn("Look at the sound before ㄹ", t1)
        self.assertNotIn("'l' sound", t1)                  # first attempt: cue only, rule not named
        t2 = " ".join(w2["feedback"])
        self.assertIn("both are said as an 'l' sound", t2)
        self.assertIn("펼리", t2)
        items = [i["text"] for i in next(d for d in w1["drills"] if d["type"] == "rule")["items"]]
        self.assertEqual(items, ["연락", "종로"])            # interleaved R1 / R2 pair

    def test_vowel_combination_contrast(self):
        w = self.run_("원", "wan")                          # 원 read as 완
        d = next(d for d in w["diagnosis"] if d["kc"] == "vowel_combos")
        self.assertEqual(d["syllables"], "원")
        self.assertIn(["원", "완"], [[i["text"] for i in x["items"]] for x in w["drills"]])


if __name__ == "__main__":
    unittest.main()
