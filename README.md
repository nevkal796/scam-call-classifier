# Scam call classifier

A text classifier for a class cybersecurity project. It reads a phone call transcript and labels it legit, human_scam (a scam run by a real person) or ai_scam (a scam that reads like an AI generated script). It also includes live detection from a microphone, a wav file or a text file.

The model uses text only. Audio features are planned later.

## Setup

```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## What is not in this repo

Raw audio, transcripts of recorded calls, datasets and trained models are left out. Some sources have licenses that restrict redistribution (the AIxBlock data is CC BY NC 4.0) and the YouTube recordings belong to their uploaders. The scripts in the data folder rebuild everything.

## Pipeline

1. Build data: data/build_legit.py, data/build_human_scam.py, data/build_extra.py, data/generate_ai_scam.py, data/generate_ai_legit.py, then data/build_dataset.py.
2. Normalize and check leakage: data/normalize.py and data/check_leakage.py.
3. Train and evaluate: train_baseline.py (TFIDF with logistic regression) and train_transformer.py (MiniLM).
4. Analyze: analyze_errors.py, paraphrase_test.py and summarize_results.py.

run_all.py runs the whole pipeline. The generator scripts and the paraphrase test need ANTHROPIC_API_KEY set in the environment.

## Use it

Web page where you speak or paste a call and see the verdict:

```
python webapp.py
```

It opens http://127.0.0.1:8765 in your browser. Press Start, allow the microphone and speak. Speech is transcribed on your computer. It needs the trained model at models/baseline.joblib, which run_all.py creates.

Classify pasted text:

```
python classify_text.py
```

Live detection from a wav file or a microphone:

```
python live_detect.py --wav call.wav
python live_detect.py --mic
```

Example scripts to paste are in demo_examples.

## Results

See results/summary.md. On a random split the baseline reaches 0.942 accuracy and 0.827 macro F1. Performance drops when a whole scam type or data source is held out, the leakage check flags that style alone predicts the source, and rewording AI scams lowers accuracy from 0.970 to 0.750. The human_scam class is the weakest because only about 31 independent real calls are available.
