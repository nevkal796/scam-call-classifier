import argparse
import json
import queue
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from classifier import load_classifier
from common import LABELS, MODELS_DIR
from data.build_human_scam import TARGET_RATE, load_audio
from data.normalize import load_ner, normalize_texts

SCAM_INDEXES = [LABELS.index("human_scam"), LABELS.index("ai_scam")]


class LiveDetector:
    def __init__(self, classifier, nlp, window_words=200, min_words=100, smoothing=0.5, alert_threshold=0.8, alert_updates=2):
        self.classifier = classifier
        self.nlp = nlp
        self.words = deque(maxlen=window_words)
        self.min_words = min_words
        self.smoothing = smoothing
        self.alert_threshold = alert_threshold
        self.alert_updates = alert_updates
        self.total_words = 0
        self.state = None
        self.streak = 0
        self.history = []

    def add_text(self, text):
        new = text.split()
        if not new:
            return None
        self.words.extend(new)
        self.total_words += len(new)
        if len(self.words) < self.min_words:
            return {"words": self.total_words, "ready": False}
        cleaned = normalize_texts([" ".join(self.words)], self.nlp)[0]
        probs = self.classifier.predict_proba([cleaned])[0]
        self.state = probs if self.state is None else self.smoothing * probs + (1 - self.smoothing) * self.state
        scam = float(self.state[SCAM_INDEXES].sum())
        self.streak = self.streak + 1 if scam >= self.alert_threshold else 0
        event = {
            "words": self.total_words,
            "ready": True,
            "probs": {name: float(p) for name, p in zip(LABELS, self.state)},
            "scam_probability": scam,
            "verdict": LABELS[int(self.state.argmax())],
            "alert": self.streak >= self.alert_updates,
        }
        self.history.append(event)
        return event


def text_chunks(path, chunk_words, delay):
    raw = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf8")
    words = raw.split()
    for i in range(0, len(words), chunk_words):
        yield " ".join(words[i : i + chunk_words])
        time.sleep(delay)


def audio_chunks_from_wav(path, seconds):
    audio = load_audio(Path(path))
    step = int(seconds * TARGET_RATE)
    for i in range(0, len(audio), step):
        yield audio[i : i + step]


def audio_chunks_from_mic(seconds, device):
    import sounddevice as sd

    blocks = queue.Queue()

    def callback(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=TARGET_RATE, channels=1, dtype="float32", callback=callback, device=device):
        buffered, count = [], 0
        while True:
            block = blocks.get()
            buffered.append(block)
            count += len(block)
            if count >= seconds * TARGET_RATE:
                yield np.concatenate(buffered)
                buffered, count = [], 0


def transcribe_stream(chunks, whisper_size):
    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_size, device="auto", compute_type="int8")
    for audio in chunks:
        if len(audio) < TARGET_RATE or float(np.sqrt(np.mean(audio**2))) < 0.003:
            continue
        segments, _ = model.transcribe(audio, language="en", vad_filter=True, condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        if text:
            yield text


def show(event):
    if not event["ready"]:
        print(f"{event['words']:5d} words  listening, waiting for enough words")
        return
    p = event["probs"]
    flag = "  ALERT likely scam" if event["alert"] else ""
    print(
        f"{event['words']:5d} words  legit {p['legit']:.2f}  human_scam {p['human_scam']:.2f}  "
        f"ai_scam {p['ai_scam']:.2f}  scam {event['scam_probability']:.2f}  verdict {event['verdict']}{flag}"
    )


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true")
    source.add_argument("--wav", default=None)
    source.add_argument("--text_file", default=None)
    parser.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--whisper_size", default="small")
    parser.add_argument("--chunk_seconds", type=float, default=8.0)
    parser.add_argument("--chunk_words", type=int, default=25)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--min_words", type=int, default=100)
    parser.add_argument("--window_words", type=int, default=200)
    parser.add_argument("--alert_threshold", type=float, default=0.8)
    parser.add_argument("--mic_device", default=None)
    parser.add_argument("--log", default=None)
    args = parser.parse_args()

    default_path = MODELS_DIR / ("baseline.joblib" if args.model == "baseline" else "transformer")
    model_path = Path(args.model_path) if args.model_path else default_path
    if not model_path.exists():
        print(f"No trained model at {model_path}. Train one first with the full split and save_model.")
        sys.exit(1)

    detector = LiveDetector(
        load_classifier(args.model, str(model_path)),
        load_ner(),
        window_words=args.window_words,
        min_words=args.min_words,
        alert_threshold=args.alert_threshold,
    )

    if args.text_file:
        texts = text_chunks(args.text_file, args.chunk_words, args.delay)
    elif args.wav:
        texts = transcribe_stream(audio_chunks_from_wav(args.wav, args.chunk_seconds), args.whisper_size)
    else:
        device = int(args.mic_device) if args.mic_device and args.mic_device.isdigit() else args.mic_device
        print("Listening. Press Control and C to stop.")
        texts = transcribe_stream(audio_chunks_from_mic(args.chunk_seconds, device), args.whisper_size)

    log = open(args.log, "a", encoding="utf8") if args.log else None
    try:
        for text in texts:
            event = detector.add_text(text)
            if event is None:
                continue
            show(event)
            if log:
                log.write(json.dumps(dict(event, text=text)) + "\n")
                log.flush()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if log:
            log.close()

    ready = [e for e in detector.history]
    if ready:
        final = ready[-1]
        print(f"Final verdict {final['verdict']} with scam probability {final['scam_probability']:.2f}")
        print(f"Alerts raised on {sum(e['alert'] for e in ready)} of {len(ready)} updates")
    else:
        print("Not enough speech was heard to make a call.")


if __name__ == "__main__":
    main()
