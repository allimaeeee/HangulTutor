"""Which sounds the tutor's syllables need, and which already have REAL (recorded) references.

    python3 tools/coverage.py --level1                 # 14 initials x 10 vowels (the sheet's Level 1)
    python3 tools/coverage.py 가 각 한국 kʰa           # any Hangul / IPA items
    python3 tools/coverage.py --level1 --finals        # also every final consonant (Level 2 sounds)
"""
import argparse, collections, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hangultutor import hangul, ipa                                    # noqa: E402
from hangultutor.reference import ReferenceStore                       # noqa: E402

L1_INITIALS = [0, 2, 3, 5, 6, 7, 9, 11, 12, 14, 15, 16, 17, 18]         # ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ
L1_VOWELS = [0, 2, 4, 6, 8, 12, 13, 17, 18, 20]                         # ㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ
FINALS = [1, 4, 7, 8, 16, 17, 21]                                       # ㄱㄴㄷㄹㅁㅂㅇ (the 7 coda sounds)


def syl(i, v, f=0):
    return chr(0xAC00 + (i * 21 + v) * 28 + f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="*")
    ap.add_argument("--level1", action="store_true")
    ap.add_argument("--finals", action="store_true")
    ap.add_argument("--missing", help="write the items that still need a real recording (one per line) to this file, e.g. for import_forvo.py")
    ap.add_argument("--refs", default=os.path.join(ROOT, "references"))
    a = ap.parse_args()
    items = list(a.items)
    if a.level1:
        items += [syl(i, v) for i in L1_INITIALS for v in L1_VOWELS]
        if a.finals:
            items += [syl(i, v, f) for i in L1_INITIALS for v in L1_VOWELS for f in FINALS]
    store = ReferenceStore(a.refs)
    need = collections.Counter()
    for it in items:
        for t in ipa.tokenize(it):
            need[t] += 1
    real = {}
    for t in need:
        ents = store._usable(ipa.canonical(t))
        real[t] = sorted({e["speaker"] for e in ents})
    whole = sum(1 for it in items if "".join(ipa.canonical(t) for t in ipa.tokenize(it)) in store.entries
                and store._usable("".join(ipa.canonical(t) for t in ipa.tokenize(it))))
    print(f"{len(items)} items, {len(need)} distinct sounds, {whole} items with a whole-item recording\n")
    print(f"{'sound':8s}{'uses':>6s}  reference")
    for t, n in sorted(need.items(), key=lambda kv: -kv[1]):
        print(f"/{t}/".ljust(8) + f"{n:>6d}  " + (", ".join(real[t]) if real[t] else "SYNTHETIC only"))
    syn = [t for t in need if not real[t]]
    if a.missing:
        miss = [it for it in dict.fromkeys(items) if any(t in syn for t in ipa.tokenize(it))]
        open(a.missing, "w", encoding="utf-8").write("\n".join(miss) + "\n")
        print(f"\nwrote {len(miss)} items needing real recordings -> {a.missing}")
    print(f"\nreal: {len(need) - len(syn)}/{len(need)} sounds.  synthetic-only: {' '.join('/'+t+'/' for t in syn)}")


if __name__ == "__main__":
    main()
