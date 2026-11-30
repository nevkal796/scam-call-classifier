import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import gcd
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.signal import resample_poly
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from classifier import load_classifier
from common import LABELS, MODELS_DIR, ROOT
from data.build_human_scam import TARGET_RATE
from data.normalize import load_ner, normalize_texts

HTML = "text/html; charset=utf-8"
SCRIPT = "text/javascript; charset=utf-8"
PLAIN = "text/plain; charset=utf-8"
FILES = {
    "/": (ROOT / "web" / "index.html", HTML),
    "/style.css": (ROOT / "web" / "style.css", "text/css; charset=utf-8"),
    "/app.js": (ROOT / "web" / "app.js", SCRIPT),
    "/tap.js": (ROOT / "web" / "tap.js", SCRIPT),
    "/samples/scam": (ROOT / "demo_examples" / "scam_tech_support.txt", PLAIN),
    "/samples/legit": (ROOT / "demo_examples" / "legit_pharmacy.txt", PLAIN),
}
POLICY = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
WINDOW_WORDS = 200
STEP_WORDS = 50
CACHE_LIMIT = 4000
MAX_AUDIO_BYTES = 12_000_000
MAX_TEXT_BYTES = 200_000
SILENCE_RMS = 0.001
TOP_WORDS = 6


def split_windows(words):
    if len(words) <= WINDOW_WORDS:
        return [" ".join(words)]
    last = len(words) - WINDOW_WORDS
    starts = [*range(0, last, STEP_WORDS), last]
    return [" ".join(words[start : start + WINDOW_WORDS]) for start in starts]


class Analyzer:
    def __init__(self, model_path, whisper_size):
        from faster_whisper import WhisperModel

        self.classifier = load_classifier("baseline", str(model_path))
        self.nlp = load_ner()
        self.whisper = WhisperModel(whisper_size, device="auto", compute_type="int8")
        self.speech_lock = threading.Lock()
        self.text_lock = threading.Lock()
        self.cache = {}

    def transcribe(self, audio, rate):
        if rate != TARGET_RATE:
            step = gcd(rate, TARGET_RATE)
            audio = resample_poly(audio, TARGET_RATE // step, rate // step).astype(np.float32)
        if len(audio) < TARGET_RATE // 2 or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
            return ""
        with self.speech_lock:
            segments, _ = self.whisper.transcribe(audio, language="en", vad_filter=True, condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments).strip()

    def score(self, pieces):
        with self.text_lock:
            missing = [piece for piece in dict.fromkeys(pieces) if piece not in self.cache]
            if len(self.cache) + len(missing) > CACHE_LIMIT:
                self.cache.clear()
                missing = list(dict.fromkeys(pieces))
            if missing:
                cleaned = normalize_texts(missing, self.nlp)
                probs = self.classifier.predict_proba(cleaned)
                self.cache.update(zip(missing, zip(cleaned, probs)))
            return [self.cache[piece] for piece in pieces]

    def analyze(self, text):
        words = text.split()
        usable = [(cleaned, probs) for cleaned, probs in self.score(split_windows(words)) if cleaned]
        if not usable:
            return {"words": len(words), "empty": True}
        legit = LABELS.index("legit")
        cleaned, probs = min(usable, key=lambda item: item[1][legit])
        named = {name: float(p) for name, p in zip(LABELS, probs)}
        toward_scam, toward_legit = self.influences(cleaned)
        return {
            "words": len(words),
            "empty": False,
            "probs": named,
            "scam_probability": named["human_scam"] + named["ai_scam"],
            "latest_probability": float(1 - usable[-1][1][legit]),
            "toward_scam": toward_scam,
            "toward_legit": toward_legit,
        }

    def influences(self, cleaned):
        vectorizer = self.classifier.model.steps[0][1]
        regression = self.classifier.model.steps[-1][1]
        classes = list(regression.classes_)
        scam = (regression.coef_[classes.index("ai_scam")] + regression.coef_[classes.index("human_scam")]) / 2
        weights = scam - regression.coef_[classes.index("legit")]
        row = vectorizer.transform([cleaned]).tocoo()
        names = vectorizer.get_feature_names_out()
        scored = sorted(
            (float(v * weights[i]), str(names[i]))
            for i, v in zip(row.col, row.data)
            if not set(names[i].split()) <= ENGLISH_STOP_WORDS
        )
        toward_scam = [name for score, name in reversed(scored) if score > 0][:TOP_WORDS]
        toward_legit = [name for score, name in scored if score < 0][:TOP_WORDS]
        return toward_scam, toward_legit


def make_handler(analyzer, port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def local_request(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in allowed_hosts:
                return False
            return origin is None or urlparse(origin).netloc in allowed_hosts

        def read_body(self, limit):
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise ValueError("Missing content length")
            if length <= 0 or length > limit:
                raise ValueError("Request is empty or too large")
            return self.rfile.read(length)

        def do_GET(self):
            if not self.local_request():
                return self.reply(403, {"error": "Local requests only"})
            found = FILES.get(urlparse(self.path).path)
            if found is None:
                return self.reply(404, {"error": "Not found"})
            path, content_type = found
            self.reply(200, path.read_bytes(), content_type)

        def do_POST(self):
            if not self.local_request():
                return self.reply(403, {"error": "Local requests only"})
            url = urlparse(self.path)
            try:
                if url.path == "/api/audio":
                    rate = int(parse_qs(url.query).get("rate", ["0"])[0])
                    if not 8000 <= rate <= 192000:
                        raise ValueError("Unsupported sample rate")
                    raw = self.read_body(MAX_AUDIO_BYTES)
                    if len(raw) % 4:
                        raise ValueError("Audio is not 32 bit float data")
                    audio = np.nan_to_num(np.frombuffer(raw, dtype="<f4")).clip(-1.0, 1.0)
                    return self.reply(200, {"text": analyzer.transcribe(audio, rate)})
                if url.path == "/api/analyze":
                    payload = json.loads(self.read_body(MAX_TEXT_BYTES).decode("utf8"))
                    text = payload.get("text") if isinstance(payload, dict) else None
                    if not isinstance(text, str):
                        raise ValueError("Text is missing")
                    return self.reply(200, analyzer.analyze(text))
                return self.reply(404, {"error": "Not found"})
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
            except Exception as error:
                print(f"Request failed: {error!r}", file=sys.stderr, flush=True)
                return self.reply(500, {"error": "The server could not process that request"})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model_path", default=str(MODELS_DIR / "baseline.joblib"))
    parser.add_argument("--whisper_size", default="small")
    parser.add_argument("--no_browser", action="store_true")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise SystemExit(f"No trained model at {args.model_path}. Follow the Build a model step in README.md first.")
    print("Loading models, this can take a minute.", flush=True)
    analyzer = Analyzer(args.model_path, args.whisper_size)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(analyzer, args.port))
    address = f"http://127.0.0.1:{args.port}"
    print(f"Ready. Open {address} in your browser. Press Control and C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
