"""Download native-speaker pronunciations from Forvo via its OFFICIAL API, then import them as references.

    export FORVO_KEY=...        # your key (Non-Profit/academic plan: 500 requests/day, no commercial use)
    python3 tools/import_forvo.py words.txt [--per-word 3] [--out forvo_clips]
    python3 tools/import_recordings.py forvo_clips/clips.csv

words.txt: one Hangul word or syllable per line. Writes mp3s + clips.csv (with username/sex/country/licence note).
Forvo requires attribution; the speaker id keeps the username. Respect the plan's limits and terms; this script does not
scrape the website. Endpoint per https://api.forvo.com/documentation/word-pronunciations/ .
NOTE: written against the documented endpoint; the JSON item fields (pathmp3, username, sex, country, rate) are the
commonly used ones but have NOT been exercised against a live key here. Run it with --limit-requests 3 first.
"""
import argparse, csv, json, os, subprocess, sys, time, urllib.parse


def build_url(key, word, per_word):
    return (f"https://apifree.forvo.com/key/{key}/format/json/action/word-pronunciations/word/"
            f"{urllib.parse.quote(word)}/language/ko/order/rate-desc/limit/{per_word}")


def parse_items(payload):
    """Forvo JSON -> list of dict(mp3, user, sex, country, rate). Tolerant of missing optional fields."""
    out = []
    for it in (payload or {}).get("items", []):
        if not it.get("pathmp3"):
            continue
        out.append({"mp3": it["pathmp3"], "user": it.get("username", "unknown"), "sex": it.get("sex", "?"),
                    "country": it.get("country", ""), "rate": it.get("rate")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words")
    ap.add_argument("--per-word", type=int, default=3)
    ap.add_argument("--out", default="forvo_clips")
    ap.add_argument("--limit-requests", type=int, default=450, help="stay under the plan's daily cap")
    a = ap.parse_args()
    key = os.environ.get("FORVO_KEY")
    if not key:
        sys.exit("Set FORVO_KEY (never commit it).")
    os.makedirs(a.out, exist_ok=True)
    rows, n = [], 0
    for w in [l.strip() for l in open(a.words, encoding="utf-8") if l.strip()]:
        if n >= a.limit_requests:
            print("request cap reached; rerun tomorrow"); break
        n += 1
        r = subprocess.run(["curl", "-sfL", "-m", "30", build_url(key, w, a.per_word)], capture_output=True)
        if r.returncode:
            print(f"{w}: request failed"); continue
        try:
            items = parse_items(json.loads(r.stdout))
        except json.JSONDecodeError:
            print(f"{w}: unexpected response (key/plan problem?): {r.stdout[:120]!r}"); continue
        for k, it in enumerate(items):
            fn = f"{abs(hash(w)) % 10**8}_{k}.mp3"
            subprocess.run(["curl", "-sfL", "-m", "60", "-o", os.path.join(a.out, fn), it["mp3"]], check=True)
            rows.append({"file": fn, "text": w, "speaker": f"forvo:{it['user']}:{it['sex']}", "source": f"forvo.com ({it['country']}, rate {it['rate']})",
                         "license": "Forvo user recording; see https://forvo.com/license/ - attribution required, non-commercial use"})
        time.sleep(0.5)
    with open(os.path.join(a.out, "clips.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "text", "speaker", "source", "license"]); wr.writeheader(); wr.writerows(rows)
    print(f"{len(rows)} clips from {n} requests -> {a.out}/clips.csv")


if __name__ == "__main__":
    main()
