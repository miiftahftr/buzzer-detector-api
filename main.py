import re
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
import scipy.sparse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_FILES = {
    "tfidf": BASE_DIR / "tfidf_vectorizer_clean.pkl",
    "scaler": BASE_DIR / "behavior_scaler_clean.pkl",
    "model": BASE_DIR / "hybrid_stacking_model_clean.pkl",
}

artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Memuat artefak model saat server menyala agar inferensi cepat."""
    missing = [p.name for p in ARTIFACT_FILES.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"File artefak model tidak ditemukan: {', '.join(missing)}")

    artifacts["tfidf"] = joblib.load(ARTIFACT_FILES["tfidf"])
    artifacts["scaler"] = joblib.load(ARTIFACT_FILES["scaler"])
    artifacts["model"] = joblib.load(ARTIFACT_FILES["model"])
    yield
    artifacts.clear()


app = FastAPI(
    title="API Klasifikasi Akun Buzzer - Hybrid Stacking Ensemble",
    version="1.0.0",
    lifespan=lifespan,
)

# Izinkan akses lintas domain dari Vercel Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Teks cuitan bahasa Inggris")
    followers_count: int = Field(0, ge=0)
    friends_count: int = Field(0, ge=0)
    statuses_count: int = Field(0, ge=0)
    account_age_days: int = Field(0, ge=0)
    favourites_count: int = Field(0, ge=0)
    listed_count: int = Field(0, ge=0)
    verified: bool = Field(False)


def clean_text(text: str) -> str:
    """Text cleaning sesuai Lampiran 1: lowercase, hapus URL, mention, hashtag, non-alfabet."""
    cleaned = text.lower()
    cleaned = re.sub(r"http\S+", "", cleaned)
    cleaned = re.sub(r"@\w+", "", cleaned)
    cleaned = re.sub(r"#\w+", "", cleaned)
    cleaned = re.sub(r"[^a-z\s]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def compute_behavior_features(req: PredictionRequest) -> list[float]:
    """Menghitung 5 fitur perilaku dengan Laplace smoothing (+1)."""
    followers_ratio = req.followers_count / (req.friends_count + 1)
    tweet_freq = req.statuses_count / (req.account_age_days + 1)
    fav_per_tweet = req.favourites_count / (req.statuses_count + 1)
    listed_ratio = req.listed_count / (req.followers_count + 1)
    verified_flag = 1.0 if req.verified else 0.0
    return [followers_ratio, tweet_freq, fav_per_tweet, listed_ratio, verified_flag]


@app.get("/health")
def health_check():
    """Endpoint ping untuk memastikan server Hugging Face aktif (tidak sleep)."""
    return {
        "status": "online",
        "model_loaded": "model" in artifacts,
        "architecture": "Hybrid Stacking Ensemble (LR + RF + XGBoost -> Meta LR)",
    }


@app.post("/predict")
def predict_account(req: PredictionRequest):
    if "model" not in artifacts:
        raise HTTPException(status_code=503, detail="Model belum siap dimuat.")

    tfidf_vectorizer = artifacts["tfidf"]
    behavior_scaler = artifacts["scaler"]
    hybrid_model = artifacts["model"]

    cleaned = clean_text(req.text)
    beh_values = compute_behavior_features(req)

    if hasattr(behavior_scaler, "feature_names_in_"):
        beh_input = pd.DataFrame(
            [beh_values], columns=list(behavior_scaler.feature_names_in_)
        )
    else:
        beh_input = np.array([beh_values], dtype=float)

    beh_scaled = behavior_scaler.transform(beh_input)
    text_tfidf = tfidf_vectorizer.transform([cleaned])
    X_hybrid = scipy.sparse.hstack([beh_scaled, text_tfidf]).tocsr()

# BARU (SESUAI PEMETAAN ASLI MODEL .PKL: 0 = Buzzer, 1 = Non-Buzzer):
    classes = list(getattr(hybrid_model, "classes_", [0, 1]))
    idx_buzzer = classes.index(0) if 0 in classes else 0
    idx_non_buzzer = classes.index(1) if 1 in classes else 1

    final_probs = hybrid_model.predict_proba(X_hybrid)[0]
    prob_buzzer = float(final_probs[idx_buzzer])
    prob_non_buzzer = float(final_probs[idx_non_buzzer])

    raw_pred = int(hybrid_model.predict(X_hybrid)[0])
    is_buzzer = (raw_pred == 0)
    prediction = 1 if is_buzzer else 0

    # Ekstrak probabilitas masing-masing Base Learner Level-0 untuk visualisasi sidang
    base_learners_probs = {}
    if hasattr(hybrid_model, "named_estimators_"):
        label_map = {
            "lr": "Logistic Regression",
            "rf": "Random Forest",
            "xgb": "XGBoost Classifier",
        }
        for key, est in hybrid_model.named_estimators_.items():
            est_probs = est.predict_proba(X_hybrid)[0]
            base_learners_probs[label_map.get(key, key)] = {
                "prob_buzzer": round(float(est_probs[idx_buzzer]), 4),
                "prob_non_buzzer": round(float(est_probs[idx_non_buzzer]), 4),
            }

    return {
        "prediction": prediction,
        "label": "Buzzer" if prediction == 1 else "Non-Buzzer",
        "prob_buzzer": round(prob_buzzer, 4),
        "prob_non_buzzer": round(prob_non_buzzer, 4),
        "cleaned_text": cleaned,
        "behavior_features": {
            "followers_ratio": round(beh_values[0], 4),
            "tweet_freq": round(beh_values[1], 4),
            "fav_per_tweet": round(beh_values[2], 4),
            "listed_ratio": round(beh_values[3], 4),
            "verified_flag": beh_values[4],
        },
        "level_0_breakdown": base_learners_probs,
    }