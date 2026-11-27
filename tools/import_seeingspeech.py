"""Download reference sounds from Seeing Speech (https://seeingspeech.ac.uk/ipa-charts/) into references/.

Run:  python3 tools/import_seeingspeech.py [--include-cardinal-vowels]
Needs: curl, ffmpeg.  Writes references/seeingspeech/*.wav and merges entries into references/manifest.json.

Why only some sounds: each clip holds several contexts (isolation, ə_ə, ɑ_ɑ ...). Only SUSTAINED consonants that
the site lists "in isolation" are cut automatically (first sustained speech run). Stops (p, t, k) and the tap ɾ have
no clean isolated token, so they stay synthesised until you cut them by hand (add `segments` in the manifest).
Vowels on the site are phonetician's CARDINAL vowels, not Korean vowel qualities, so they are off by default and
flagged `"use": false` when included.

LICENSE: pages credit "University of Glasgow, 2018" and state no reuse terms. PROJECT DECISION: kept as ACADEMIC,
NON-COMMERCIAL USE ONLY references. Do not redistribute the audio or deploy it in a commercial product without permission
from the Seeing Speech project. The audio is therefore .gitignored.
"""
import argparse, html, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hangultutor import audio                                   # noqa: E402
from hangultutor.config import Config                           # noqa: E402
from hangultutor.features import extract, speech_runs           # noqa: E402

BASE = "https://www.seeingspeech.ac.uk"
CONSONANTS = {1: ["m", "n", "ŋ", "s", "h", "l", "j"], 3: ["ɕ", "w"]}
CARDINAL = {4: ["i", "ɯ", "u", "e", "o", "ɛ", "ʌ", "a"]}


def curl(url, out=None):
    r = subprocess.run(["curl", "-sfL", "-m", "90", "-A", "Mozilla/5.0", url], capture_output=True, check=True)
    if out:
        open(out, "wb").write(r.stdout)
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-cardinal-vowels", action="store_true")
    ap.add_argument("--refs", default=os.path.join(ROOT, "references"))
    a = ap.parse_args()
    cfg = Config()
    want = dict(CONSONANTS)
    if a.include_cardinal_vowels:
        want.update(CARDINAL)
    outdir = os.path.join(a.refs, "seeingspeech")
    os.makedirs(outdir, exist_ok=True)
    mpath = os.path.join(a.refs, "manifest.json")
    manifest = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {"entries": {}}
    tmp = tempfile.mkdtemp()
    for chart, syms in want.items():
        page = curl(f"{BASE}/ipa-charts/?chart={chart}").decode("utf-8")
        ids = {html.unescape(s): i for i, s in re.findall(r'id="(video-\d+-\d+-\d+-\d+)"[^>]*>([^<]*)<', page)}
        for s in syms:
            meta = json.loads(curl(f"{BASE}/ajax/getIPAVideo.php?chart={chart}&datatype=1&speaker=1&id={ids[s].split('-')[4]}"))
            if "in isolation" not in (meta.get("context") or "") and chart != 4:
                print(f"skip /{s}/: no isolated token"); continue
            mp4, wav = os.path.join(tmp, "c.mp4"), os.path.join(tmp, "c.wav")
            curl(f"{BASE}/recording/{meta['reference']}.mp4", mp4)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
            x, _ = audio.load(wav, cfg.sample_rate)
            runs = [r for r in speech_runs(extract(x, cfg), 150, 250)]
            if not runs:
                print(f"skip /{s}/: no sustained segment"); continue
            hop = cfg.sample_rate * cfg.hop_ms / 1000
            a0, b0 = int(runs[0][0] * hop), int(runs[0][1] * hop)
            name = f"ss_{meta['reference']}.wav"
            audio.write_wav(os.path.join(outdir, name), x[a0:b0], cfg.sample_rate)
            entry = {"file": f"seeingspeech/{name}", "speaker": "SS-" + meta["name"].split()[0],
                     "source": f"{BASE}/ipa-charts/ ({meta['comments']}, {meta['datatype']})",
                     "license": f"{meta['copyright']} - reuse terms not stated. ACADEMIC, NON-COMMERCIAL USE ONLY (project decision); do not redistribute.", "segments": [[s, 0.0, (b0 - a0) / cfg.sample_rate]]}
            if chart == 4:
                entry["use"] = False
                entry["note"] = "cardinal vowel; not a Korean vowel quality"
            manifest["entries"].setdefault(s, [])
            manifest["entries"][s] = [e for e in manifest["entries"][s] if e.get("speaker") != entry["speaker"]] + [entry]
            print(f"ok /{s}/ {(b0 - a0) / cfg.sample_rate:.2f}s", flush=True)
            json.dump(manifest, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)   # save as we go


if __name__ == "__main__":
    main()
