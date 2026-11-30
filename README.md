# Scam Call Detector

A class cybersecurity project (CSCE 477) that reads what is said on a phone call and estimates whether it is a scam.

* [What it does](#what-it-does)
* [Requirements](#requirements)
* [Installation](#installation)
* [Build a model](#build-a-model)
* [Usage](#usage)
* [Testing](#testing)
* [Results and limitations](#results-and-limitations)
* [Data sources and licenses](#data-sources-and-licenses)
* [Project layout](#project-layout)
* [Troubleshooting](#troubleshooting)

## What it does

Each call is labeled as one of three classes.

| Label | Meaning |
| --- | --- |
| `legit` | A normal call, such as a pharmacy, a clinic or a bank follow up |
| `human_scam` | A scam run by a real person |
| `ai_scam` | A scam that reads like a script written by a language model |

The scam score shown to the user is the `human_scam` probability plus the `ai_scam` probability.

How it works:

1. Speech is turned into text on your computer with Whisper.
2. The text is cleaned: names are masked, and speaker labels, punctuation, filler words and opening greetings are removed.
3. The main model counts words and word pairs (TFIDF) and classifies them with logistic regression. A MiniLM transformer is included for comparison.
4. The web page reports the riskiest 200 word stretch of the call, so later small talk does not hide an earlier scam.

The model uses text only. It does not analyze voices, and `ai_scam` does not mean an AI voice was detected.

## Requirements

* Python 3.12. Developed and tested on Windows 11. Other systems have not been tested.
* An internet connection for the first setup: Python packages, the spaCy language model, the datasets and the Whisper speech model (about 460 MB, downloaded the first time speech is used).
* A microphone and Chrome or Edge for the web page.
* No GPU is needed.
* An Anthropic API key only if you want to reproduce the full dataset. The quick setup does not need one.

Python dependencies are pinned in [requirements.txt](requirements.txt):

| Package | Used for |
| --- | --- |
| scikit-learn, scipy, numpy, joblib | Main model, evaluation and audio resampling |
| pandas, pyarrow, huggingface_hub | Downloading and preparing data |
| spacy | Finding and masking names |
| faster-whisper | Speech to text |
| sounddevice | Microphone input for the command line detector |
| torch, transformers | Transformer model |
| anthropic | Generating synthetic calls and the paraphrase test |
| tqdm | Progress display |

## Installation

```
git clone https://github.com/nevkal796/scam-call-classifier.git
cd scam-call-classifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

On macOS or Linux the activation command is `source .venv/bin/activate`.

## Build a model

Datasets and trained models are not stored in this repository, so build a model once before using the detector. Run every command from the project folder.

### Quick setup, no API key

Uses only public datasets (about 100 MB of downloads).

```
python -m data.build_legit
python -m data.build_extra
python -m data.build_dataset --allow_partial
python -m data.normalize
python train_baseline.py --split full --save_model models/baseline.joblib
```

`build_dataset` reports missing parts in this setup. That is expected, because the scam examples come from `build_extra`. The `normalize` step is slow and can take 20 minutes or more on a laptop.

This quick model is trained on less data than the one behind the reported results: it has only 20 human scam calls. In our check it still ranked every demo scam above every demo normal call, with weaker separation (scam scores from 48% to 96%, normal calls 18% and 24%).

### Full setup, reproduces the reported pipeline

Needs `ANTHROPIC_API_KEY` set in the environment, which is billed by Anthropic, and a 940 MB audio download that is transcribed on your computer. Expect several hours in total.

```
python -m data.build_legit
python -m data.build_extra
python -m data.build_human_scam --download --confirm_large_download
python -m data.generate_ai_scam
python run_all.py --with_transformer
```

`run_all.py` generates the synthetic legit calls, combines and cleans the data, runs every evaluation, saves the models in `models`, runs the paraphrase test and rewrites `results`. Leave out `--with_transformer` to skip the slow transformer runs. Generated text differs between runs, so your numbers will not match ours exactly.

Never commit API keys.

## Usage

### Web page

```
python webapp.py
```

It loads for up to a minute and then opens http://127.0.0.1:8765. Use `--port` to pick another port and `--no_browser` to keep the browser closed.

| Control | What it does |
| --- | --- |
| Start listening | Begins a new call. Allow the microphone when asked |
| Pause and Resume | Releases the microphone and later continues the same call |
| End call | Finishes the transcript and keeps the result on screen |
| New call | Clears the finished call and starts another |
| Scam sample, Normal sample | Loads an example without a microphone |
| Clear | Discards the current call |

You can also type or paste a call into the transcript box.

| Scam score | Verdict |
| --- | --- |
| Fewer than 30 words | Keep talking |
| Below 35% with under 100 words | No scam signs yet |
| Below 35% | Looks legit |
| 35% to under 50% | Unsure |
| 50% to under 80% | Suspicious |
| 80% or more | Likely scam |

The page also shows the score for each label, the words that raised or lowered the risk, and a graph of the latest part of the call over time. It only accepts connections from your own computer, and audio is not sent to any outside service.

### Command line

Classify pasted text or a file:

```
python classify_text.py
python classify_text.py --file demo_examples/scam_tech_support.txt
```

Live detection from a microphone or a wav file, with an alert when the score stays at 80% or higher for two updates:

```
python live_detect.py --mic
python live_detect.py --wav call.wav
python live_detect.py --text_file demo_examples/scam_tech_support.txt
```

Add `--model transformer --model_path models/transformer_random` to use the transformer if you trained it.

## Testing

### Automated tests

```
python -m unittest discover -s tests -v
```

These run in seconds after installation and need no downloads of data, no API key and no microphone.

| File | Covers |
| --- | --- |
| `tests/test_normalize.py` | Text cleaning and cutting calls into 100 to 200 word windows |
| `tests/test_common.py` | Train and test splits never sharing a call, dataset checks and metrics |
| `tests/test_detection.py` | Riskiest window logic, live alerts, and the web server including rejected input and blocked outside requests |
| `tests/test_model.py` | Demo scams score above demo normal calls. Skipped until `models/baseline.joblib` exists |

### Manual check of the web page

Do this after building a model.

1. Run `python webapp.py`.
2. Press **Normal sample**. The verdict should be on the low side. With the full model it reads **Looks legit** at about 9%.
3. Press **Scam sample**. It should read **Likely scam**, about 98% with the full model.
4. Press **Start listening** and read `demo_examples/scam_tech_support.txt` aloud. Text should appear within about 15 seconds and a verdict after 30 words.
5. Press **Pause**, check that the timer stops, press **Resume**, then **End call**.

Quick setup scores differ from the full model figures. Microphone transcription varies with the speaker and the room.

### Evaluating the models

These commands rewrite files in `results`, so run them only if you want new numbers.

```
python train_baseline.py --split random
python train_baseline.py --split holdout --holdout_type tech_support
python train_baseline.py --split source --holdout_source bothbosu_agents
python train_transformer.py --split random
python -m data.check_leakage
python analyze_errors.py
python paraphrase_test.py --model baseline
python summarize_results.py
```

The paraphrase test needs `ANTHROPIC_API_KEY`. Scam types and source names available for holdout depend on the data you built.

## Results and limitations

Full details, per class scores and confusion matrices are in [results/summary.md](results/summary.md).

| Main model test | Accuracy | Macro F1 |
| --- | --- | --- |
| Random split | 0.942 | 0.827 |
| Held out tech support scams | 0.840 | 0.720 |
| Held out prize and lottery scams | 0.894 | 0.656 |
| Held out bank fraud scams | 0.909 | 0.611 |

* **Human scams are the weak class.** On the random split, recall for `human_scam` is 0.43. Only about 31 real human scam calls were available.
* **New data sources are hard.** With a whole source held out, macro F1 ranges from 0.09 to 0.62.
* **Style leaks the source.** A check that guesses the data source from writing style alone succeeds far above chance, so the model may rely partly on style.
* **Rewording helps scammers.** After AI scam text was paraphrased, accuracy on it fell from 0.970 to 0.750.
* **Transformer numbers are older.** They come from a run on an earlier, smaller version of the data (random split macro F1 0.741) and are not comparable with the table above.
* **Not a safety product.** Polite or unusual scams can score low, and ordinary speech can read as Unsure. Do not rely on it to decide whether to trust a caller.

## Data sources and licenses

No data is redistributed here. The scripts download or generate it.

| Source | Used for | License |
| --- | --- | --- |
| `AIxBlock/92k-real-world-call-center-scripts-english` | Real normal calls | CC BY NC 4.0 (non commercial) |
| `BothBosu/multi-agent-scam-conversation` | Synthetic normal and AI scam calls | Apache 2.0 |
| `BothBosu/scam-dialogue` | Synthetic normal and AI scam calls | Apache 2.0 |
| `shakeleoatmeal/phone-scam-detection-synthetic` | Synthetic normal and AI scam calls | MIT |
| `BothBosu/youtube-scam-conversations` | Human scam transcripts | Apache 2.0 |
| `sumitkant/scam-nonscam-youtube-calls` | Human scam audio, transcribed with Whisper | None stated. Recordings belong to their uploaders |
| Calls generated through the Anthropic API | Synthetic normal and AI scam calls | Generated for this project |

All sources are on Hugging Face except the generated calls. The example calls in `demo_examples` were written for demonstration.

## Project layout

| Path | Contents |
| --- | --- |
| `webapp.py`, `web/` | Web page and its local server |
| `classify_text.py`, `live_detect.py`, `classifier.py` | Command line tools and model loading |
| `data/` | Scripts that download, generate, combine and clean data |
| `train_baseline.py`, `train_transformer.py`, `common.py` | Training, splits and metrics |
| `analyze_errors.py`, `paraphrase_test.py`, `summarize_results.py`, `run_all.py` | Analysis and the full pipeline |
| `make_placeholder_data.py` | Tiny template data for trying the pipeline only |
| `results/` | Saved evaluation results |
| `demo_examples/` | Example calls |
| `tests/` | Automated tests |

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No module named numpy` | A different virtual environment is active. Activate the one where you installed the requirements |
| `No trained model` | Follow [Build a model](#build-a-model) |
| No text appears while speaking | Check the microphone mute key and system sound settings, allow the microphone in the browser, or pick another microphone on the page |
| `Can't find model 'en_core_web_sm'` | Run `python -m spacy download en_core_web_sm` |
| Port already in use | Run `python webapp.py --port 8800` |
