# SMS spam classifier

Learning project: classify SMS messages from the public UCI SMS Spam Collection as **ham** or **spam**.

Work so far lives under `spam/`: a Jupyter notebook for exploration and training, a shared text cleaner, saved model artifacts, and a small FastAPI predictor.

## Progress so far

1. **Environment** — Python 3.13 virtualenv at `spam/.venv`, with Jupyter, pandas, and scikit-learn.
2. **Load data** — `collections/SMSSpamCollection` is tab-separated with no header (`label`, `message`). About 5572 labeled messages.
3. **Clean text** — lowercase, strip punctuation, drop English stop words. Encoded labels: `ham` → `0`, `spam` → `1`.
4. **Train / test split** — 80% / 20%, `random_state=42`, stratified by label so spam/ham ratio stays similar in both sets (~4457 train, ~1115 test).
5. **Vectorize** — `TfidfVectorizer` fitted on **train** text only; test text is `transform`ed with the same vocabulary.
6. **Train** — `LogisticRegression(max_iter=1000, class_weight="balanced")`.
7. **Evaluate on unseen test data** — confusion matrix, accuracy, precision, recall, F1, classification report.
8. **Precision vs recall trade-off** — threshold sweep over `P(spam)` at 0.3 / 0.5 / 0.7, plus inspection of false positives (ham marked spam) and false negatives (spam marked ham).
9. **Export** — fitted vectorizer and classifier saved as `vectorizer.joblib` and `model.joblib`.
10. **Serve** — `POST /predict` on FastAPI: clean → vectorize → predict, returning label, 0/1 class, and spam probability.

## Latest test metrics (`main.ipynb`)

Default threshold `0.5`, positive class = spam:

| | ham | spam |
|---|---|---|
| precision | 0.99 | 0.91 |
| recall | 0.99 | 0.91 |
| F1 | 0.99 | 0.91 |

- Accuracy ≈ **0.976**
- Confusion matrix: `[[953, 13], [14, 135]]`  
  (953 ham correctly kept, 13 ham flagged as spam, 14 spam missed, 135 spam caught)

Threshold trade-off on the same test set:

| threshold | spam precision | spam recall | meaning |
|---|---|---|---|
| 0.3 | ~0.67 | ~0.94 | catch more spam; more legitimate messages flagged |
| 0.5 | ~0.91 | ~0.91 | current default |
| 0.7 | 1.00 | ~0.82 | almost no false spam; more spam slips through |

## Layout

```text
cwm/
  Readme.md
  spam/
    main.ipynb          # full training + evaluation notebook
    modules.py          # clean_text (shared by notebook and API)
    app.py              # FastAPI /predict
    collections/SMSSpamCollection
    requirements.txt
    vectorizer.joblib
    model.joblib
    .venv/              # local only; not committed
```

## Setup

From the repo root:

```bash
cd spam
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use the venv interpreter as the notebook kernel. Prefer `python -m jupyter notebook` so Jupyter runs from `.venv`, not a system or conda kernel.

`app.py` needs FastAPI and uvicorn (`pip install fastapi uvicorn` if they are not already in the venv).

## Run

**Notebook** (from `spam/` with the venv active):

```bash
python -m jupyter notebook
```

Open `main.ipynb` and run cells top to bottom: load → clean → split → TF-IDF → fit → evaluate → dump artifacts.

**API** (from `spam/`, after `model.joblib` and `vectorizer.joblib` exist):

```bash
python -m uvicorn app:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Free entry in 2 a weekly competition"}'
```

Example response shape:

```json
{
  "label": "spam",
  "prediction": 1,
  "spam_probability": 0.93
}
```

## Pipeline (mental model)

```text
raw SMS → clean_text → split
  train text ──fit_transform──► X_train ──fit──► model
  test text  ──transform──────► X_test  ──predict──► metrics
  new text   ──clean + transform──► predict API
```

Bag-of-words / TF-IDF matrices are sparse: each row is one message, each column is one vocabulary token, and most cells are 0. Number tokens such as phone prefixes stay if the cleaner keeps digits.

## Notes

- Accuracy alone is a weak metric here because ham is the majority class. Spam precision and recall describe the real trade-off: catching more spam can flag more legitimate messages.
- For email-style products, false positives (ham marked spam) are costly. For security / phishing, false negatives (spam missed) are costly.
- The API must use the same `clean_text` and the saved vectorizer that trained the model. Re-fitting on new text would break feature alignment.
