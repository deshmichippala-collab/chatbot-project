# ShopBot - Intent-Based Customer Support Chatbot

A retrieval/rule-based chatbot for a fictional online store (**ShopEasy**). It classifies user intent with
classical ML (TF-IDF + Logistic Regression), manages simple multi-turn dialogue (slot filling + confirmation),
and is served over a Flask REST API with a small HTML/JS chat UI.

![demo](docs/demo.gif)

## Features
- **Intent classification** - 15 intents, 300 training utterances (`data/intents.json`)
- **Dialogue management** - asks for a missing order ID, validates it, confirms before cancelling, remembers context per session
- **Fallback handling** - low-confidence (< 0.40) or out-of-scope queries get a safe fallback; typing `agent` escalates to a human
- **API** - `POST /chat`, `POST /reset`, `GET /health`, `GET /intents`
- **UI** - dark/light-mode aware web chat at `/`, shows predicted intent + confidence
- **Evaluation** - cross-validation, hold-out report, separate paraphrase test set, out-of-scope rejection, threshold analysis
- **Tests** - 12 pytest tests (NLU, dialogue flows, API)

## Quick start
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py          # trains, compares 3 models, saves models/intent_model.joblib + reports/
python evaluate.py       # held-out paraphrases + out-of-scope + threshold sweep
python -m pytest -q      # run tests
python app.py            # open http://127.0.0.1:5000
```
Try order IDs **10001-10004** (see `data/orders.json`). Example API call:
```bash
curl -X POST http://127.0.0.1:5000/chat -H "Content-Type: application/json" \
     -d '{"message": "where is my order"}'
```
Response: `{"reply": "...", "intent": "order_status", "confidence": 0.955, "alternatives": [...], "session_id": "..."}`
Send the returned `session_id` on later calls to keep conversation context.

## Project structure
```
data/intents.json      intent dataset (tags, patterns, responses, required slots)
data/test_set.json     separate hand-written paraphrases + 15 out-of-scope queries
data/orders.json       mock order database
chatbot/preprocess.py  text normalisation (shared by train & inference)
chatbot/model.py       feature pipeline + candidate models + save/load
chatbot/engine.py      NLU + dialogue manager (Session state, slot filling, confirmation)
train.py               train / compare / save model, plots
evaluate.py            extended evaluation + coverage + threshold trade-off
app.py                 Flask API server (serves static/index.html)
static/index.html      chat UI
tests/                 pytest suite
reports/               metrics.json, confusion matrix, comparison and threshold charts
make_demo_gif.py       regenerates docs/demo.gif from a real bot conversation
```

## Architecture
```
 user ──> Web UI / REST client ──> Flask /chat ──> Chatbot.reply()
                                                    │
                       ┌────────────────────────────┤
                       ▼                            ▼
              Dialogue manager               Intent classifier
        (pending slot? confirmation?)    normalize → TF-IDF(word 1-2g + char 2-5g)
        (escalation keyword? order DB)        → Logistic Regression → P(intent)
                       │                            │
                       └──── confidence < 0.40 ─────┴──> fallback response
```
Design choices:
- **Word + char n-gram TF-IDF** - word n-grams capture phrases; char n-grams tolerate typos ("shiping", "refnd").
- **Linear models over RNN/transformers** - with 300 short utterances a linear model is faster to train, easier to debug and
  doesn't overfit. The pipeline interface (`predict_proba`) lets you swap in a transformer later without touching the engine.
- **Confidence threshold** chosen from the sweep in `evaluate.py` (see below).

## Dataset
Hand-written for this project (no external source): 15 intents x 20 utterances = 300 examples, covering greeting, goodbye,
thanks, order status, cancel order, return/refund, shipping, payments, discounts, working hours, account help, human
handoff, bot identity, product availability and complaints. Cleaning steps: lowercasing, contraction expansion
(`can't → can not`), slang mapping (`thx → thanks`), punctuation removal, whitespace normalisation. Classes are balanced.

## Results
| Model | 5-fold CV acc (train 80%) | Hold-out acc | Macro-F1 |
|---|---|---|---|
| Naive Bayes | 0.729 ± 0.037 | 0.833 | 0.828 |
| Calibrated LinearSVC | 0.742 ± 0.054 | 0.850 | 0.847 |
| **Logistic Regression (selected)** | **0.754 ± 0.043** | 0.833 | 0.829 |

(Selected by CV accuracy; hold-out set is only 60 samples, so ±5 pts is noise.)

**Separate paraphrase test set (60 unseen phrasings): 90.0 % accuracy.** All 15 intents are covered (>= 2/4 correct each;
13 of 15 at 3/4 or 4/4). Per-intent counts are in `reports/evaluation_output.txt`.

**Confidence threshold trade-off** (60 in-scope + 15 out-of-scope queries):

| Threshold | In-scope answered correctly | Out-of-scope rejected |
|---|---|---|
| 0.30 | 90.0% | 33.3% |
| **0.40 (chosen)** | **90.0%** | **60.0%** |
| 0.50 | 83.3% | 80.0% |
| 0.60 | 76.7% | 86.7% |

Charts: `reports/confusion_matrix.png`, `reports/model_comparison.png`, `reports/threshold_tradeoff.png`.

## Insights & limitations
- Most errors are between semantically close intents (`greeting`↔`goodbye` for "good day to you", `cancel_order`↔`contact_human`).
- Short, vague inputs are the hardest; the fallback + "agent" escape hatch handle them gracefully.
- Out-of-scope rejection is only 60% at the chosen threshold - a TF-IDF model has no real notion of "unknown". Next steps: add an
  explicit `out_of_scope` class with negative examples, or use sentence embeddings with a distance-based rejector.
- Only 20 examples/intent; adding more data (or paraphrase augmentation) is the most effective way to improve accuracy.
- Sessions are in-memory (lost on restart) and orders are mocked; production would use Redis/DB and a real order API.
- Cancelling an order mutates the in-memory mock DB until the server restarts.

## Possible extensions
Transformer / sentence-embedding classifier, RNN (LSTM) baseline for comparison, entity extraction with spaCy, multilingual
(Hindi) intents, Telegram/WhatsApp webhook, Docker file, logging of unknown queries for retraining.

## Submission checklist
- [x] Intent dataset JSON - `data/intents.json`
- [x] Training script - `train.py`
- [x] API server - `app.py`; demo GIF - `docs/demo.gif` (record a screen video of the web UI too if your course requires video)
- [x] README with dataset source, method, results and insights
