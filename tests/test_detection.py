import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import spacy

from live_detect import LiveDetector
from webapp import STEP_WORDS, WINDOW_WORDS, Analyzer, make_handler, split_windows


class KeywordClassifier:
    def predict_proba(self, texts):
        return np.array([[0.05, 0.05, 0.9] if "giftcard" in text else [0.9, 0.05, 0.05] for text in texts])


class FakeAnalyzer(Analyzer):
    def __init__(self):
        self.classifier = KeywordClassifier()
        self.nlp = spacy.blank("en")
        self.text_lock = threading.Lock()
        self.cache = {}

    def influences(self, cleaned):
        return [], []

    def transcribe(self, audio, rate):
        return f"heard {len(audio)} samples at {rate}"


def numbered(count, prefix="calm"):
    return " ".join(f"{prefix}{i}" for i in range(count))


class WindowTests(unittest.TestCase):
    def test_short_text_is_one_window(self):
        self.assertEqual(split_windows(["a", "b"]), ["a b"])

    def test_long_text_is_fully_covered(self):
        words = numbered(WINDOW_WORDS * 3 + STEP_WORDS // 2).split()
        windows = [piece.split() for piece in split_windows(words)]
        self.assertEqual({w for piece in windows for w in piece}, set(words))
        self.assertTrue(all(len(piece) == WINDOW_WORDS for piece in windows))
        self.assertEqual(windows[-1][-1], words[-1])


class RiskTests(unittest.TestCase):
    def test_early_scam_is_remembered_after_small_talk(self):
        result = FakeAnalyzer().analyze("please buy a giftcard " + numbered(900))
        self.assertGreater(result["scam_probability"], 0.9)
        self.assertLess(result["latest_probability"], 0.2)

    def test_text_without_words_is_empty(self):
        self.assertTrue(FakeAnalyzer().analyze("... !!!")["empty"])


class LiveDetectorTests(unittest.TestCase):
    def test_waits_for_enough_words_then_alerts(self):
        detector = LiveDetector(KeywordClassifier(), spacy.blank("en"), min_words=5, alert_updates=2)
        self.assertFalse(detector.add_text("giftcard now")["ready"])
        first = detector.add_text("send the giftcard code today please")
        second = detector.add_text("hurry")
        self.assertFalse(first["alert"])
        self.assertTrue(second["alert"])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), None)
        cls.server.RequestHandlerClass = make_handler(FakeAnalyzer(), cls.server.server_port)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, data=None, headers=None):
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers, error.read()

    def test_page_files_are_served_with_a_security_policy(self):
        for path in ("/", "/style.css", "/app.js", "/tap.js", "/samples/scam", "/samples/legit"):
            status, headers, body = self.request(path)
            self.assertEqual(status, 200, path)
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
            self.assertTrue(body)

    def test_other_files_are_not_served(self):
        for path in ("/webapp.py", "/../common.py", "/web/app.js"):
            self.assertEqual(self.request(path)[0], 404, path)

    def test_requests_from_other_sites_are_refused(self):
        status = self.request("/api/analyze", b'{"text": "hi"}', {"Origin": "http://example.com"})[0]
        self.assertEqual(status, 403)

    def test_analyze_returns_a_scam_score(self):
        status, _, body = self.request("/api/analyze", json.dumps({"text": "buy a giftcard"}).encode())
        self.assertEqual(status, 200)
        self.assertGreater(json.loads(body)["scam_probability"], 0.9)

    def test_audio_is_passed_to_transcription(self):
        status, _, body = self.request("/api/audio?rate=16000", np.zeros(10, dtype="<f4").tobytes())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["text"], "heard 10 samples at 16000")

    def test_bad_input_is_rejected(self):
        self.assertEqual(self.request("/api/audio?rate=5", b"0000")[0], 400)
        self.assertEqual(self.request("/api/audio?rate=16000", b"abc")[0], 400)
        self.assertEqual(self.request("/api/analyze", b"not json")[0], 400)
        self.assertEqual(self.request("/api/analyze", b'{"text": 5}')[0], 400)


if __name__ == "__main__":
    unittest.main()
