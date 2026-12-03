"""Learners press Record and say "hmm... I don't know..." before (or after) the real attempt."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from hangultutor import hangul, ipa, synth
from test_pipeline import FS, analyze


def tk(t):
    return synth.sequence(ipa.tokenize(t), 150, 1.08)[0]


HUM = np.concatenate([tk("m"), tk("m"), tk("mɯ"), tk("m")])              # "hmm..."
IDK = np.concatenate([tk("ai"), tk("tonno"), tk("noo")])                 # "i don't know"


def build(parts, lead=0.3):
    """parts: [(signal, silence_after_s)] -> (audio, start_ms of each part, end_ms)."""
    out, starts, t = [np.zeros(int(lead * FS))], [], lead
    for x, gap in parts:
        starts.append(t * 1000)
        out += [x, np.zeros(int(gap * FS))]
        t += len(x) / FS + gap
    y = np.concatenate(out)
    return (y + 0.003 * np.random.default_rng(1).standard_normal(len(y))).astype("f4"), starts, t * 1000


class Filler(unittest.TestCase):
    TARGET = "심리"

    def word(self, said=None):
        return tk(said or hangul.to_ipa(self.TARGET))

    def run_(self, parts, **kw):
        x, starts, end = build(parts)
        return analyze(x, [self.TARGET], include_visuals=False, **kw)["words"][0], starts, end

    def test_leading_filler_is_not_scored(self):
        clean, _, _ = self.run_([(self.word(), 0.3)])
        for parts in ([(HUM, 0.8), (self.word(), 0.3)], [(HUM, 0.6), (IDK, 0.5), (self.word(), 0.3)]):
            w, starts, _ = self.run_(parts)
            self.assertTrue(w["passed"], w["feedback"])
            self.assertAlmostEqual(w["score"], clean["score"], delta=0.03)
            t = w["timing"]
            self.assertAlmostEqual(t["onset_ms_abs"], starts[-1], delta=120)          # onset = the attempt, not the hum
            self.assertAlmostEqual(t["first_sound_ms_abs"], starts[0], delta=120)
            self.assertGreater(t["leading_speech_ms"], 500)
            self.assertEqual(t["trailing_speech_ms"], 0)

    def test_trailing_filler_is_not_scored(self):
        w, starts, _ = self.run_([(self.word(), 0.5), (IDK, 0.3)])
        self.assertTrue(w["passed"], w["feedback"])
        self.assertGreater(w["timing"]["trailing_speech_ms"], 1000)
        self.assertEqual(w["timing"]["leading_speech_ms"], 0)

    def test_filler_longer_than_attempt_with_click_times(self):
        """Regression: the click path kept only the run overlapping the window most, i.e. the longer filler."""
        x, starts, end = build([(HUM, 0.6), (IDK, 0.5), (self.word(), 0.2)])
        r = analyze(x, [self.TARGET], next_click_ms=[end - 100], include_visuals=False)
        w = r["words"][0]
        self.assertTrue(w["passed"], w["feedback"])
        self.assertAlmostEqual(r["summary"][0]["response_ms"], starts[-1], delta=120)   # time before the ATTEMPT, not the "hmm"
        self.assertLess(w["timing"]["first_sound_ms_abs"], w["timing"]["onset_ms_abs"] - 2000)

    def test_wrong_attempt_after_filler_still_diagnosed(self):
        w, _, _ = self.run_([(HUM, 0.8), (self.word(hangul.to_ipa(self.TARGET).replace("i", "ɯ", 1)), 0.3)])
        self.assertFalse(w["passed"])
        self.assertFalse(w.get("no_attempt"))
        self.assertTrue([t for t in w["tokens"] if not t["ok"]])

    def test_only_filler_means_no_attempt(self):
        w, _, _ = self.run_([(HUM, 0.6), (IDK, 0.3)])
        self.assertTrue(w["no_attempt"])
        self.assertFalse(w["passed"])
        self.assertEqual(w["tokens"], [])
        self.assertIn("didn't hear an attempt", w["feedback"][0])
        self.assertIsNone(w["timing"]["onset_ms_abs"])

    def test_no_attempt_is_reported_not_crashed_in_batch(self):
        x, starts, end = build([(HUM, 0.5), (IDK, 0.4)])
        r = analyze(x, [self.TARGET], next_click_ms=[end - 100], include_visuals=False)
        self.assertTrue(r["ok"])
        self.assertIsNone(r["summary"][0]["response_ms"])
        self.assertFalse(r["passed"])


if __name__ == "__main__":
    unittest.main()
