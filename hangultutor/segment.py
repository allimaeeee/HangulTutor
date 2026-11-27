"""Split a whole-word recording into per-sound spans by aligning it to the synthesised reference of the same IPA
(DTW on MFCCs), and read/write Praat TextGrids so a human can correct the boundaries.

Alignment boundaries are approximate (tens of ms): fine for vowels and sonorants, rough for stop closures/bursts.
Always eyeball TextGrids for recordings that will serve as references."""
import numpy as np

from . import synth
from .config import Config
from .features import extract, speech_runs
from . import compare


def auto_segments(x: np.ndarray, tokens: list, cfg: Config | None = None):
    """-> list of (token, start_s, end_s) in the coordinates of `x` (the untrimmed recording)."""
    cfg = cfg or Config()
    f = extract(x, cfg)
    runs = speech_runs(f, 1e9, 30)
    if not runs:
        raise ValueError("no speech found")
    a0, b0 = runs[0][0], runs[-1][1]
    pad = int(20 / cfg.hop_ms)
    a0, b0 = max(0, a0 - pad), min(f.n_frames, b0 + pad)
    xs = x[a0 * f.hop: b0 * f.hop]
    fs_ = extract(xs, cfg)
    best = None
    for f0, sc in ((120.0, 1.0), (205.0, 1.17)):                       # male/female template, keep the better path
        sx, spans = synth.sequence(tokens, f0, sc)
        # trim template like the reference store does so frame spans are comparable
        ft = extract(sx, cfg)
        r = speech_runs(ft, 1e9, 20)
        ta = max(0, (r[0][0] - pad)) * ft.hop if r else 0
        tb = min(ft.n_frames, (r[-1][1] + pad)) * ft.hop if r else len(sx)
        sx = sx[ta:tb]
        ft = extract(sx, cfg)
        pi, pj, D = compare.dtw(ft, fs_)
        cost = D[pi, pj].mean()
        if best is None or cost < best[0]:
            best = (cost, spans, ta, ft, pi, pj)
    _, spans, ta, ft, pi, pj = best
    hop_s = ft.hop / ft.fs
    out = []
    for tk, s, e in spans:
        ra = min(ft.n_frames - 1, max(0, int(round((s - ta / ft.fs) / hop_s))))
        rb = min(ft.n_frames, max(ra + 1, int(round((e - ta / ft.fs) / hop_s))))
        js = pj[(pi >= ra) & (pi < rb)]
        ja, jb = (int(js.min()), int(js.max()) + 1) if len(js) else (0, 1)
        out.append((tk, (a0 + ja) * f.hop / f.fs, (a0 + jb) * f.hop / f.fs))
    return out


# ---------------------------------------------------------------- Praat TextGrid (long text format, one interval tier)
def write_textgrid(path: str, segments: list, duration: float, tier="sounds"):
    iv = []
    t = 0.0
    for tk, s, e in segments:
        s = max(s, t)
        if s > t + 1e-6:
            iv.append(("", t, s))
        iv.append((tk, s, max(e, s + 1e-3)))
        t = iv[-1][2]
    if t < duration:
        iv.append(("", t, duration))
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {duration}", "tiers? <exists>",
             "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"', f'        name = "{tier}"',
             "        xmin = 0", f"        xmax = {duration}", f"        intervals: size = {len(iv)}"]
    for k, (txt, s, e) in enumerate(iv, 1):
        lines += [f"        intervals [{k}]:", f"            xmin = {s}", f"            xmax = {e}", f'            text = "{txt}"']
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def read_textgrid(path: str):
    """-> [(label, start_s, end_s)] for non-empty intervals of the first interval tier."""
    import re
    t = open(path, encoding="utf-8").read()
    out = []
    for m in re.finditer(r"xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = \"(.*?)\"", t, flags=re.S):
        lo, hi, txt = float(m.group(1)), float(m.group(2)), m.group(3).strip()
        if txt:
            out.append((txt, lo, hi))
    return out
