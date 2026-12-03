import csv, json, os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import numpy as np

from hangultutor import Config, analyze, audio, hangul, ipa, synth
from hangultutor.reference import ReferenceStore
from hangultutor.segment import auto_segments, read_textgrid, write_textgrid

FS = 16000


class HangulToIPA(unittest.TestCase):
    def test_level1_and_level2_syllables(self):
        exp = {"가": "ka", "카": "kʰa", "까": "k͈a", "시": "ɕi", "샤": "ɕa", "자": "tɕa", "쟈": "tɕa", "차": "tɕʰa", "하": "ha",
               "라": "ɾa", "아": "a", "야": "ja", "어": "ʌ", "여": "jʌ", "으": "ɯ", "의": "ɰi",
               "각": "kak̚", "간": "kan", "갇": "kat̚", "갈": "kal", "감": "kam", "갑": "kap̚", "강": "kaŋ", "갔": "kat̚",
               "갉": "kak̚", "갊": "kam", "값": "kap̚"}          # the last three match the sheet's "rr" column (gak, gam, gap)
        for h, i in exp.items():
            self.assertEqual(hangul.to_ipa(h), i, h)

    def test_liaison_and_words(self):
        self.assertEqual(hangul.to_ipa("음악"), "ɯmak̚")
        self.assertEqual(hangul.to_ipa("먹어요"), "mʌkʌjo")
        self.assertEqual(hangul.to_ipa("좋아"), "tɕoa")

    def test_tokenize_accepts_hangul_and_all_sounds_are_known(self):
        self.assertEqual(ipa.tokenize("카"), ["kʰ", "a"])
        for i in range(19):                                   # every initial x every vowel x every final must tokenise + classify
            for v in range(21):
                for f in range(28):
                    for t in ipa.tokenize(chr(0xAC00 + (i * 21 + v) * 28 + f)):
                        ipa.classify(t)

    def test_hangul_target_scores_like_ipa(self):
        cfg = Config(formant_backend="lpc")
        store = ReferenceStore(tempfile.mkdtemp(), cfg)
        x, _ = synth.sequence(ipa.tokenize("kʰa"), 150, 1.08)
        x = np.concatenate([np.zeros(6400), x, np.zeros(6400)])
        a = analyze(x, ["카"], cfg=cfg, store=store, include_visuals=False)["words"][0]
        b = analyze(x, ["kʰa"], cfg=cfg, store=store, include_visuals=False)["words"][0]
        self.assertEqual(a["score"], b["score"])


class PronunciationRules(unittest.TestCase):
    CASES = {"국물": "kuŋmul", "학교": "hak̚k͈jo", "먹다": "mʌk̚t͈a", "좋다": "tɕotʰa", "좋아": "tɕoa", "많이": "mani",
             "같이": "katɕʰi", "굳이": "kutɕi", "신라": "ɕilːa", "칼날": "kʰalːal", "입학": "ipʰak̚", "못해": "motʰɛ",
             "읽고": "ilk͈o", "읽어": "ilkʌ", "값이": "kap̚ɕ͈i", "없어요": "ʌp̚s͈ʌjo", "앉아": "antɕa", "심리": "ɕimni",
             "종로": "tɕoŋno", "국립": "kuŋnip̚", "놓는": "nonnɯn", "음악": "ɯmak̚", "먹어요": "mʌkʌjo", "있다": "it̚t͈a",
             "옷이": "oɕi", "밖에": "pak͈e", "희": "hi", "의": "ɰi", "한국 어": "hanku kʌ",
             "연락": "jʌlːak̚", "일년": "ilːjʌn", "어려워요": "ʌɾjʌwʌjo", "한국어": "hankukʌ",
             "국립공원": "kuŋnip̚k͈oŋwʌn"}

    def test_rules(self):
        for h, i in self.CASES.items():
            self.assertEqual(hangul.to_ipa(h), i, h)

    def test_mixed_hangul_and_ipa(self):
        self.assertEqual(ipa.tokenize("카 ta"), ["kʰ", "a", "t", "a"])
        self.assertEqual(ipa.tokenize("저는 kʰa"), ipa.tokenize(hangul.to_ipa("저는") + "kʰa"))


class Segmenting(unittest.TestCase):
    def test_auto_segments_close_to_truth(self):
        toks = ipa.tokenize("한국")
        x, true = synth.sequence(toks, 150, 1.08)
        x = np.concatenate([np.zeros(5000), x, np.zeros(5000)])
        est = auto_segments(x.astype("f4"), toks)
        err = [abs((s + e) / 2 + 5000 / FS - (es + ee) / 2) for (_, s, e), (_, es, ee) in zip(true, est)]
        self.assertLess(max(err), 0.06)                      # every sound's centre within 60 ms

    def test_textgrid_roundtrip(self):
        p = os.path.join(tempfile.mkdtemp(), "a.TextGrid")
        write_textgrid(p, [("kʰ", 0.1, 0.2), ("a", 0.2, 0.5)], 0.7)
        self.assertEqual([(t, round(s, 3), round(e, 3)) for t, s, e in read_textgrid(p)], [("kʰ", 0.1, 0.2), ("a", 0.2, 0.5)])


class ImportRecordings(unittest.TestCase):
    def test_csv_import_then_used_as_reference(self):
        from import_recordings import import_clips
        d = tempfile.mkdtemp()
        x, _ = synth.sequence(ipa.tokenize("카"), 130, 1.0)
        audio.write_wav(os.path.join(d, "ka1.wav"), np.concatenate([np.zeros(4000), x, np.zeros(4000)]), FS)
        with open(os.path.join(d, "clips.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["file", "text", "speaker", "source", "license"])
            w.writerow(["ka1.wav", "카", "KR-M1", "test", "CC0"])
        refs = os.path.join(d, "refs")
        rep = import_clips(os.path.join(d, "clips.csv"), refs, os.path.join(refs, "textgrids"))
        self.assertIn("via auto", rep[0][1])
        self.assertTrue(os.path.exists(os.path.join(refs, "textgrids", "ka1.TextGrid")))   # for human review in Praat
        man = json.load(open(os.path.join(refs, "manifest.json"), encoding="utf-8"))["entries"]
        ent = man["kʰa"][0]
        self.assertEqual(ent["segments_source"], "auto"); self.assertEqual([s[0] for s in ent["segments"]], ["kʰ", "a"])
        clips = ReferenceStore(refs).get_all("카")
        self.assertEqual(clips[0].source, "recording:KR-M1")
        # a corrected TextGrid takes precedence on re-import
        write_textgrid(os.path.join(refs, "textgrids", "ka1.TextGrid"), [("kʰ", 0.30, 0.40), ("a", 0.40, 0.6)], 0.8)
        rep = import_clips(os.path.join(d, "clips.csv"), refs, os.path.join(refs, "textgrids"))
        self.assertIn("via textgrid", rep[0][1])


class ForvoParsing(unittest.TestCase):
    def test_parse_items(self):
        import import_forvo as f
        items = f.parse_items({"items": [{"pathmp3": "https://x/1.mp3", "username": "u1", "sex": "f", "country": "South Korea", "rate": 3},
                                         {"username": "nopath"}]})
        self.assertEqual(items, [{"mp3": "https://x/1.mp3", "user": "u1", "sex": "f", "country": "South Korea", "rate": 3}])
        self.assertIn("/language/ko/", f.build_url("KEY", "가", 3))


if __name__ == "__main__":
    unittest.main()
