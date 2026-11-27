"""Import native-speaker recordings (Forvo downloads, your own recordings, ...) as references.

    python3 tools/import_recordings.py clips.csv [--refs references] [--textgrids references/textgrids]

clips.csv columns:  file, text, speaker, source, license
    file     audio path (wav/mp3/webm/...; mp3 etc. need ffmpeg), relative to the CSV
    text     what was said: Hangul ("가", "한국") or IPA ("kʰa")
    speaker  e.g. "forvo:someuser:f" or "KR-F1"  (use one stable id per person; the best-matching speaker wins at scoring time)
    source / license   kept in the manifest for attribution

Segmentation: if <textgrids>/<clip>.TextGrid exists it is used (one non-empty interval per sound, in order, labelled with
the IPA token); otherwise sounds are located by aligning to the synthesised reference and a TextGrid is WRITTEN for
you to open in Praat, fix, and re-run. Entries from unreviewed auto-segmentation carry "segments_source": "auto".
"""
import argparse, csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hangultutor import audio, ipa                                   # noqa: E402
from hangultutor.config import Config                                # noqa: E402
from hangultutor.segment import auto_segments, read_textgrid, write_textgrid   # noqa: E402


def import_clips(csv_path, refs, textgrids, cfg=None):
    cfg = cfg or Config()
    base = os.path.dirname(os.path.abspath(csv_path))
    os.makedirs(os.path.join(refs, "recordings"), exist_ok=True)
    os.makedirs(textgrids, exist_ok=True)
    mpath = os.path.join(refs, "manifest.json")
    man = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {"entries": {}}
    report = []
    for row in csv.DictReader(open(csv_path, encoding="utf-8")):
        toks = ipa.tokenize(row["text"])
        key = "".join(ipa.canonical(t) for t in toks)
        x, fs = audio.load(os.path.join(base, row["file"]), cfg.sample_rate)
        x = x / (np_abs_max(x) or 1.0) * 0.5
        stem = os.path.splitext(os.path.basename(row["file"]))[0]
        tg = os.path.join(textgrids, stem + ".TextGrid")
        if len(toks) == 1:
            segs, how = [(toks[0], 0.0, len(x) / fs)], "single"
        elif os.path.exists(tg):
            segs, how = read_textgrid(tg), "textgrid"
            if len(segs) != len(toks):
                report.append((stem, f"SKIPPED: TextGrid has {len(segs)} intervals, expected {len(toks)} ({toks})")); continue
        else:
            segs, how = auto_segments(x, toks, cfg), "auto"
            write_textgrid(tg, segs, len(x) / fs)
        name = f"{row['speaker'].replace(':', '_').replace('/', '_')}__{stem}.wav"
        audio.write_wav(os.path.join(refs, "recordings", name), x, fs)
        ent = {"file": f"recordings/{name}", "speaker": row["speaker"], "source": row.get("source", ""),
               "license": row.get("license", ""), "text": row["text"], "segments": [[t, round(s, 4), round(e, 4)] for t, s, e in segs]}
        if how == "auto":
            ent["segments_source"] = "auto"
        man["entries"].setdefault(key, [])
        man["entries"][key] = [e for e in man["entries"][key] if e.get("file") != ent["file"]] + [ent]
        report.append((stem, f"ok /{key}/ via {how}" + (f"  -> review {tg}" if how == "auto" else "")))
    json.dump(man, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return report


def np_abs_max(x):
    import numpy as np
    return float(np.abs(x).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--refs", default=os.path.join(ROOT, "references"))
    ap.add_argument("--textgrids", default=None)
    a = ap.parse_args()
    for stem, msg in import_clips(a.csv, a.refs, a.textgrids or os.path.join(a.refs, "textgrids")):
        print(f"{stem}: {msg}")


if __name__ == "__main__":
    main()
