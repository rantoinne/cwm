from fastapi import FastAPI
from pydantic import BaseModel
import joblib

from modules import clean_text

vectorizer = joblib.load("vectorizer.joblib")
clf = joblib.load("model.joblib")

app = FastAPI()

class PredictRequest(BaseModel):
  text: str

@app.post("/predict")
def predict(body: PredictRequest):
  cleaned = clean_text(body.text)
  vec = vectorizer.transform([cleaned])
  pred = int(clf.predict(vec)[0])
  proba = float(clf.predict_proba(vec)[0][1])

  return {
    "label": "spam" if pred == 1 else "ham",
    "prediction": pred,
    "spam_probability": proba,
  }
