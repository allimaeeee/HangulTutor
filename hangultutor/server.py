"""Minimal stdlib HTTP service for CTAT (JavaScript) to call.

POST /analyze  JSON:
  { "audio_b64": "<base64 of the MediaRecorder blob: webm/ogg/wav/...>",
    "targets":   ["kʰa", "a", "ɯ"],          // one IPA string per item (single or multi-sound)
    "next_click_ms": [1800, 3900, 6000],      // optional; ms since Record was pressed
    "hint_level": 1 }                         // optional; attempt number (int or one per item). >=2 explains rules
-> the JSON produced by hangultutor.analyze (scores, per-token metrics, feedback, visuals).
GET /reference?ipa=kʰa -> reference WAV (the 'sample recording' shown beside the student's).
POST /warm {targets:[...]} -> loads those references into the cache (call when a batch starts).
GET /health
"""
import argparse
import base64
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import audio
from .config import Config
from .pipeline import analyze
from .reference import ReferenceStore

CFG = Config()
STORE = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")          # CTAT tutors load from file:// or other origins
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, b"")

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/health":
            return self._send(200, b'{"ok":true}')
        if u.path == "/reference":
            ipa_str = urllib.parse.parse_qs(u.query).get("ipa", [""])[0]
            try:
                clip = STORE.get_all(ipa_str)[0]
            except (ValueError, KeyError) as e:
                return self._send(404, json.dumps({"error": str(e)}).encode())
            return self._send(200, audio.wav_bytes(clip.audio, clip.fs), "audio/wav")
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path == "/warm":                                      # preload references while the student is speaking
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                bad = []
                for t in req["targets"]:
                    try:
                        STORE.get_all(t)
                    except (ValueError, KeyError):
                        bad.append(t)
                return self._send(200, json.dumps({"ok": True, "unavailable": bad}).encode())
            except (KeyError, ValueError) as e:
                return self._send(400, json.dumps({"ok": False, "error": str(e)}).encode())
        if self.path != "/analyze":
            return self._send(404, b'{"error":"not found"}')
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            x, _ = audio.decode(base64.b64decode(req["audio_b64"]), CFG.sample_rate)
            res = analyze(x, req["targets"], req.get("next_click_ms"), STORE, CFG,
                          include_visuals=req.get("include_visuals", True),
                          include_spectrogram=req.get("include_spectrogram", False),
                          hint_level=req.get("hint_level", 1))
            self._send(200, json.dumps(res, allow_nan=False).encode())
        except (KeyError, ValueError, RuntimeError) as e:
            self._send(400, json.dumps({"ok": False, "error": str(e)}).encode())

    def log_message(self, *a):
        pass


def main():
    global STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="references")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-synth", action="store_true", help="refuse to fall back to synthesised references")
    a = ap.parse_args()
    STORE = ReferenceStore(a.refs, CFG, allow_synth=not a.no_synth)
    print(f"HangulTutor analysis on http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
