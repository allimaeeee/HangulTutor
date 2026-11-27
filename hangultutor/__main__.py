"""CLI:  python -m hangultutor recording.wav kʰa a ɯ [--clicks 1800 3900 6000] [--out out_dir] [--refs references]"""
import argparse
import json

from . import Config, analyze_file
from .reference import ReferenceStore


def main():
    ap = argparse.ArgumentParser(prog="hangultutor")
    ap.add_argument("audio")
    ap.add_argument("targets", nargs="+", help="IPA per item, e.g. a kʰa tɕʰʌ")
    ap.add_argument("--clicks", nargs="*", type=float, help="'next' click times in ms since recording start")
    ap.add_argument("--refs", default="references")
    ap.add_argument("--out", help="directory for student/reference clips")
    ap.add_argument("--visuals", action="store_true", help="include spectrogram/formant arrays in the JSON")
    a = ap.parse_args()
    cfg = Config()
    r = analyze_file(a.audio, a.targets, next_click_ms=a.clicks, store=ReferenceStore(a.refs, cfg), cfg=cfg,
                     out_dir=a.out, include_visuals=a.visuals)
    print(json.dumps(r, ensure_ascii=False, indent=2))


main()
