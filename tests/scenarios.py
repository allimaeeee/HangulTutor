import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tempfile
from hangultutor import analyze as _analyze, Config
from hangultutor.reference import ReferenceStore
_CFG = Config(formant_backend="lpc")
_STORE = ReferenceStore(tempfile.mkdtemp(), _CFG)      # synthetic references only


def analyze(*a, **k):
    k.setdefault("cfg", _CFG); k.setdefault("store", _STORE)
    return _analyze(*a, **k)
from hangultutor import synth, ipa

def student(tokens, f0=150.0, scale=1.08, noise=0.003):
    x, _ = synth.sequence(ipa.tokenize(tokens) if isinstance(tokens, str) else tokens, f0, scale)
    rng = np.random.default_rng(1)
    pad = np.zeros(int(0.4 * 16000))
    return np.concatenate([pad, x, pad]) + noise * rng.standard_normal(len(x) + len(pad) * 2).astype(np.float32)

def show(label, r):
    w = r["words"][0]
    print(f"{label:34s} score={w.get('score')} pass={w.get('passed')}  tok=",
          [(t['token'], t['score'], t['metrics']) for t in w.get('tokens', [])][:3] if '-v' in sys.argv else [(t['token'], t['score']) for t in w.get('tokens', [])],
          w.get('feedback', w.get('error')))

if __name__ == "__main__":
    cases = [("a vs a (same, other speaker)", "a", "a"), ("a vs ʌ (wrong vowel)", "ʌ", "a"),
             ("i vs a", "i", "a"), ("u vs ɯ", "u", "ɯ"), ("ɯ vs ɯ", "ɯ", "ɯ"),
             ("kʰa vs kʰa", "kʰa", "kʰa"), ("ka (plain) vs kʰa", "ka", "kʰa"), ("k͈a vs kʰa", "k͈a", "kʰa"),
             ("sa vs s͈a", "sa", "s͈a"), ("ta vs ka", "ta", "ka"), ("tɕʰʌ vs tɕʰʌ", "tɕʰʌ", "tɕʰʌ"),
             ("ɾɯm vs ɾɯm", "ɾɯm", "ɾɯm"), ("pʌ vs pʌ", "pʌ", "pʌ"), ("ma vs na", "ma", "na")]
    for label, said, target in cases:
        r = analyze(student(said), [target], include_visuals=False)
        show(label, r)
