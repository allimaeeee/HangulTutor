"""Extract the Korean VOWEL recordings from Ohio State's interactive IPA chart (CC BY-NC) into references/.

Source: Philip Neal Whitman, Intercultural English Language Programs, The Ohio State University, 2023,
        https://ielp.ehe.osu.edu/files/2025/09/IPA_Korean.pdf   (Creative Commons Attribution-NonCommercial)
Run:    python3 tools/import_ohio_state.py          (needs: curl, pypdf, numpy)

The chart embeds one 44.1 kHz audio clip per button; button field names identify the sound.

What is imported, and why only this (all checked by measurement, see ARCHITECTURE.md):
  * Vowels i a u ɯ o ʌ: single male speaker (f0 ≈ 100 Hz), sustained, formants plausible for Korean.
    Cropped to a steady 350 ms so the duration metric compares like with like.
  * e and ɛ are SKIPPED: both buttons are linked to the same clip, which is not a vowel recording.
  * Consonant clips are SKIPPED: they are generic IPA [Cə, əCə] tokens shared with other languages' charts (the
    documentation says so), and their VOT does not follow the Korean tense/lax/aspirated pattern (measured:
    chart-"tense" /k/ has longer VOT than "lax" /kʰ/). They would teach the wrong contrast.
"""
import hashlib, io, json, os, subprocess, sys, tempfile, wave
import numpy as np
import pypdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://ielp.ehe.osu.edu/files/2025/09/IPA_Korean.pdf"
FIELD_TO_VOWEL = {"cl_frnt_unrnd": "i", "cl_bk_unrnd": "ɯ", "cl_bk_rnd": "u", "cl-mid_bk_rnd": "o",
                  "op-mid_bk_unrnd": "ʌ", "op_frnt_unrnd": "a"}
LICENSE = "CC BY-NC 4.0 - Philip Neal Whitman, OSU Intercultural English Language Programs, 2023"
KEEP_S = 0.35


def steady_crop(x, fs, keep_s=KEEP_S):
    """Centre of the sustained vowel (by energy), with 15 ms fades."""
    win = int(0.02 * fs)
    e = np.array([np.sqrt(np.mean(x[i:i + win] ** 2)) for i in range(0, len(x) - win, win // 2)])
    act = np.where(e > e.max() * 0.2)[0]
    a, b = act[0] * win // 2, act[-1] * win // 2 + win
    mid, n = (a + b) // 2, int(keep_s * fs)
    s = max(a, mid - n // 2)
    y = x[s:s + n].astype(np.float64)
    f = int(0.015 * fs)
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return y


def main():
    refs = os.path.join(ROOT, "references")
    outdir = os.path.join(refs, "ohio_state")
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(tempfile.mkdtemp(), "kor.pdf")
    subprocess.run(["curl", "-sfL", "-m", "120", "-A", "Mozilla/5.0", "-o", pdf, URL], check=True)
    r = pypdf.PdfReader(pdf)
    clips = {}
    for a in r.pages[2]["/Annots"].get_object():                 # page 3 = vowel chart (IPA)
        o = a.get_object()
        so = o["/A"]["/Sound"].get_object()
        pcm = np.frombuffer(so.get_data()[: len(so.get_data()) // 2 * 2], ">i2").astype(np.float64) / 32768
        name = o["/T"] if "/T" in o else o["/Parent"]["/T"]      # field name sits on the widget or its parent
        clips[str(name)] = (pcm, int(so["/R"]))
    dup = {h for h in (hashlib.md5(c[0].tobytes()).hexdigest() for c in clips.values())
           if sum(hashlib.md5(c[0].tobytes()).hexdigest() == h for c in clips.values()) > 1}
    mpath = os.path.join(refs, "manifest.json")
    man = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {"entries": {}}
    for field, v in FIELD_TO_VOWEL.items():
        pcm, fs = clips[field]
        if hashlib.md5(pcm.tobytes()).hexdigest() in dup:
            print(f"skip /{v}/: clip shared with another button"); continue
        y = steady_crop(pcm, fs)
        name = f"osu_{v}.wav"
        with wave.open(os.path.join(outdir, name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs); w.writeframes((y * 32767).astype("<i2").tobytes())
        ent = {"file": f"ohio_state/{name}", "speaker": "OSU-Whitman-M", "source": URL, "license": LICENSE,
               "segments": [[v, 0.0, len(y) / fs]]}
        man["entries"][v] = [e for e in man["entries"].get(v, []) if e.get("speaker") != ent["speaker"]] + [ent]
        print(f"ok /{v}/ {len(y) / fs:.2f}s")
    json.dump(man, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
