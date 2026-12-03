import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from hangultutor.reference import ReferenceStore
from hangultutor import Config, analyze as _analyze, audio, ipa, synth
from hangultutor.reference import ReferenceStore

FS = 16000
# Synthetic test speakers are built from all-pole resonators, the model LPC assumes; Praat adds artifacts on such
# artificial sources, so tests pin LPC. (On real recordings Praat is the better tracker; see ARCHITECTURE.md.)
CFG = Config(formant_backend="lpc")
import tempfile
SYNTH_ONLY = ReferenceStore(tempfile.mkdtemp(), CFG)        # empty folder: never picks up real recordings in references/


def analyze(*a, **k):
    k.setdefault("cfg", CFG)
    k.setdefault("store", SYNTH_ONLY)
    return _analyze(*a, **k)


def say(tokens, f0=150.0, scale=1.08):
    x, _ = synth.sequence(ipa.tokenize(tokens) if isinstance(tokens, str) else tokens, f0, scale)
    return x


def recording(items, gap=0.6, lead=0.4):
    """Concatenate items with silence; returns (audio, click_times_ms) like the CTAT recorder."""
    rng = np.random.default_rng(3)
    parts, clicks, t = [np.zeros(int(lead * FS))], [], lead
    for it in items:
        x = say(it)
        parts += [x, np.zeros(int(gap * FS))]
        t += len(x) / FS + gap * 0.5            # student clicks "next" mid-gap
        clicks.append(t * 1000)
        t += gap * 0.5
    y = np.concatenate(parts)
    return (y + 0.003 * rng.standard_normal(len(y))).astype(np.float32), clicks


class Tokenizer(unittest.TestCase):
    def test_single_and_multi(self):
        self.assertEqual(ipa.tokenize("/a/"), ["a"])
        self.assertEqual(ipa.tokenize("kʰa"), ["kʰ", "a"])
        self.assertEqual(ipa.tokenize("t͈ɕʌ"), ["t͈ɕ", "ʌ"])
        self.assertEqual(ipa.tokenize("a.ɾɯm"), ["a", "ɾ", "ɯ", "m"])

    def test_unknown_symbol(self):
        with self.assertRaises(ValueError):
            ipa.classify("ʘ")


class Pipeline(unittest.TestCase):
    def test_single_correct_and_wrong(self):
        x, _ = recording(["a"])
        self.assertTrue(analyze(x, "a", include_visuals=False)["words"][0]["passed"])
        bad = analyze(x, "i", include_visuals=False)["words"][0]
        self.assertFalse(bad["passed"])
        self.assertTrue(any("like ㅏ" in f for f in bad["feedback"]))

    def test_multi_sound_target(self):
        x, _ = recording(["kʰa"])
        r = analyze(x, ["kʰa"], include_visuals=False)["words"][0]
        self.assertEqual([t["token"] for t in r["tokens"]], ["kʰ", "a"])
        self.assertTrue(r["passed"])

    def test_clicks_split_series(self):
        x, clicks = recording(["a", "kʰa", "ɯ"])
        r = analyze(x, ["a", "kʰa", "ɯ"], next_click_ms=clicks, include_visuals=False)
        self.assertEqual([w["passed"] for w in r["words"]], [True, True, True])
        self.assertTrue(r["passed"])
        # one item wrong -> only that one fails
        r = analyze(x, ["a", "kʰa", "i"], next_click_ms=clicks, include_visuals=False)
        self.assertEqual([w["passed"] for w in r["words"]], [True, True, False])

    def test_silence_split_without_clicks(self):
        x, _ = recording(["a", "ɯ"])
        r = analyze(x, ["a", "ɯ"], include_visuals=False)
        self.assertTrue(r["ok"] and r["passed"])

    def test_click_count_mismatch(self):
        x, clicks = recording(["a", "ɯ"])
        r = analyze(x, ["a", "ɯ"], next_click_ms=clicks + [9999, 99999], include_visuals=False)
        self.assertFalse(r["ok"])

    def test_silent_recording_rejected(self):
        r = analyze(np.zeros(FS, np.float32), "a")
        self.assertFalse(r["ok"])

    def test_visuals_and_json(self):
        import json
        x, _ = recording(["kʰa"])
        r = analyze(x, "kʰa")
        v = r["words"][0]["visuals"]["student"]
        self.assertTrue(v["waveform"]["max"] and v["formants_hz"])
        self.assertNotIn("spectrogram_db", v)                      # opt-in: ~1 MB, unused by the learner UI
        json.dumps(r)
        v2 = analyze(x, "kʰa", include_spectrogram=True)["words"][0]["visuals"]["student"]
        self.assertTrue(v2["spectrogram_db"]["data"])

    def test_wav_roundtrip_decode(self):
        x, _ = recording(["a"])
        y, fs = audio.decode(audio.wav_bytes(x, FS))
        self.assertEqual(fs, FS)
        self.assertTrue(analyze(y, "a", include_visuals=False)["words"][0]["passed"])


SENT = ["tɕʰ", "ʌ", "m", "a", "kʰ", "ɯ", "ɾ", "a", "s", "a", "n"]
SENT_IPA = "tɕʰʌ.ma kʰɯ.ɾa, san!"          # spaces/punctuation are ignored


class LongerUtterances(unittest.TestCase):
    def _run(self, toks, target):
        x, _ = recording([toks])
        return analyze(x, [target], include_visuals=False)["words"][0]

    def test_coda_stop_tracked_not_scored(self):
        w = self._run(["kʰ", "a", "k̚"], "kʰak̚")
        self.assertTrue(w["passed"])
        self.assertIsNone(w["tokens"][2]["score"])

    def test_sentence_correct_passes(self):
        w = self._run(SENT, SENT_IPA)
        self.assertEqual(len(w["tokens"]), 11)
        self.assertTrue(w["passed"], w["feedback"])

    def test_sentence_wrong_vowel_localised(self):
        wrong = SENT[:5] + ["i"] + SENT[6:]
        w = self._run(wrong, SENT_IPA)
        self.assertFalse(w["passed"])
        self.assertEqual([t["token"] for t in w["tokens"] if not t["ok"]], ["ɯ"])

    def test_aspirated_vs_plain_midsentence(self):
        """Needs Praat's voicing tracker: the built-in one cannot time VOT reliably (see ARCHITECTURE.md)."""
        from hangultutor.features import praat_available
        if not praat_available():
            self.skipTest("praat-parselmouth not installed")
        cfg = Config(formant_backend="praat")
        store = ReferenceStore(tempfile.mkdtemp(), cfg)
        x, _ = recording([SENT[:4] + ["k"] + SENT[5:]])
        w = _analyze(x, [SENT_IPA], cfg=cfg, store=store, include_visuals=False)["words"][0]
        self.assertFalse(w["passed"])
        self.assertIn("f0", w["tokens"][4]["metrics"])

    def test_dense_speech_not_truncated_by_vad(self):
        """Regression: noise floor taken from speech frames cut long utterances short."""
        x, _ = recording([SENT])
        w = analyze(x, [SENT_IPA], include_visuals=False)["words"][0]
        self.assertGreater(w["timing"]["speech_ms"], 1600)


class StudentMetrics(unittest.TestCase):
    def test_response_time_and_accuracy_per_word(self):
        x, clicks = recording(["ka", "mi"], gap=0.6, lead=1.2)       # 1.2 s before item 1, 0.3 s after click 1
        r = analyze(x, ["ka", "mi"], next_click_ms=clicks, include_visuals=False)
        a, b = r["summary"]
        self.assertAlmostEqual(a["response_ms"], 1200, delta=120)
        self.assertAlmostEqual(b["response_ms"], 300, delta=120)
        self.assertTrue(0 <= a["accuracy"] <= 1 and a["passed"] and b["passed"])

    def test_response_time_unknown_without_clicks(self):
        x, _ = recording(["ka", "mi"], gap=0.6, lead=0.5)
        r = analyze(x, ["ka", "mi"], include_visuals=False)
        self.assertIsNotNone(r["summary"][0]["response_ms"])
        self.assertIsNone(r["summary"][1]["response_ms"])


class Level3(unittest.TestCase):
    """Hangul words/phrases/sentences, pauses between words, pronunciation rules."""
    S1, S2 = "저는 한국어를 공부해요", "국물이 맛있어요"

    @staticmethod
    def say(ipa_str, gap=0.0, f0=150, scale=1.08):
        from hangultutor import hangul
        parts = [np.zeros(6400)]
        for w in ipa_str.split(" "):
            x, _ = synth.sequence(ipa.tokenize(w), f0, scale)
            parts += [x, np.zeros(int(gap * FS))]
        y = np.concatenate(parts + [np.zeros(6400)])
        return (y + 0.002 * np.random.default_rng(1).standard_normal(len(y))).astype("f4")

    def run_(self, audio_, target):
        return analyze(audio_, [target], include_visuals=False)["words"][0]

    def test_sentence_with_and_without_pauses(self):
        from hangultutor import hangul
        for gap in (0.0, 0.6):
            w = self.run_(self.say(hangul.to_ipa(self.S1), gap), self.S1)
            self.assertTrue(w["passed"], (gap, w["feedback"]))
        self.assertEqual(self.run_(self.say(hangul.to_ipa(self.S1), 0.6), self.S1)["timing"]["pauses"]["count"], 2)

    def test_hangul_and_ipa_targets_equivalent(self):
        from hangultutor import hangul
        x = self.say(hangul.to_ipa(self.S1))
        self.assertEqual(self.run_(x, self.S1)["score"], self.run_(x, hangul.to_ipa(self.S1))["score"])

    def test_wrong_vowel_in_sentence_localised(self):
        from hangultutor import hangul
        w = self.run_(self.say(hangul.to_ipa(self.S1).replace("kʌ", "ki", 1)), self.S1)
        self.assertFalse(w["passed"])
        self.assertEqual([t["token"] for t in w["tokens"] if not t["ok"]], ["ʌ"])

    def test_ignoring_nasalisation_is_caught(self):
        from hangultutor import hangul
        said = hangul.to_ipa(self.S2).replace("kuŋmuɾi", "kuk̚muɾi")          # 국물 read as [kukmul]
        self.assertTrue(self.run_(self.say(hangul.to_ipa(self.S2)), self.S2)["passed"])
        w = self.run_(self.say(said), self.S2)
        self.assertFalse(w["passed"])
        self.assertEqual([t["token"] for t in w["tokens"] if not t["ok"]], ["ŋ"])


class DTW(unittest.TestCase):
    def test_vectorised_matches_reference(self):
        from hangultutor import compare
        rng = np.random.default_rng(0)

        class F:
            pass
        for n, m in [(30, 40), (60, 55), (80, 120)]:
            a, b = F(), F()
            a.mfcc, b.mfcc = rng.standard_normal((12, n)), rng.standard_normal((12, m))
            pi, pj, D = compare.dtw(a, b)
            qi, qj = compare.dtw_reference(D)
            self.assertTrue((pi == qi).all() and (pj == qj).all())


class Store(unittest.TestCase):
    def test_recorded_entry_preferred(self):
        import json
        import tempfile
        d = tempfile.mkdtemp()
        audio.write_wav(os.path.join(d, "a.wav"), say("a", 130, 1.0), FS)
        json.dump({"entries": {"a": [{"file": "a.wav", "speaker": "T1"}]}}, open(os.path.join(d, "manifest.json"), "w"))
        clips = ReferenceStore(d, CFG).get_all("a")
        self.assertEqual([c.source for c in clips], ["recording:T1"])
        with self.assertRaises(KeyError):
            ReferenceStore(d, CFG, allow_synth=False).get_all("i")


if __name__ == "__main__":
    unittest.main()
