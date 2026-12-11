<div align="center">

# 🛡️ Buzzer Detector API

**REST API untuk Klasifikasi Akun Buzzer Media Sosial**

![Python](https://img.shields.io/badge/Python-3.13.18-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189FDD?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

_Purwarupa Sistem Tugas Akhir (Skripsi) — Program Studi Informatika, Universitas AMIKOM Yogyakarta_

</div>

---

## 📌 Ringkasan Proyek

**Buzzer Detector API** adalah layanan _backend_ berbasis **FastAPI** untuk mendeteksi akun buzzer pada platform media sosial X (Twitter) menggunakan model Hybrid Stacking Ensemble 2-Level.

Repositori ini terpisah dari antarmuka pengguna ([`buzzer-detector-ui`](https://github.com/MiftahElfn/buzzer-detector-ui)) agar proses komputasi _machine learning_ terisolasi di dalam kontainer Docker.

---

## 🧠 Arsitektur Model Hybrid Stacking (2-Level)

Model menggabungkan **5 fitur perilaku** dan **5.000 fitur TF-IDF** (teks) menjadi vektor 5.005 fitur untuk klasifikasi.

**Level-0 (Base Learners):**

- Logistic Regression
- Random Forest
- XGBoost Classifier

**Level-1 (Meta-Learner):**

- Logistic Regression (menggabungkan prediksi Level-0)

### 📊 Performa Model

| Metrik            | Skor   |
| ----------------- | ------ |
| Akurasi           | 97,22% |
| ROC-AUC           | 0,9913 |
| PR-AUC            | 0,9477 |
| F1-Score (Buzzer) | 0,9282 |

---

## 📁 Struktur Repositori

```text
buzzer-detector-api/
├── Dockerfile                          # Konfigurasi container untuk deployment
├── requirements.txt                    # Dependensi Python
├── main.py                             # Aplikasi FastAPI (/health & /predict)
├── tfidf_vectorizer_clean.pkl          # TF-IDF Vectorizer terlatih
├── behavior_scaler_clean.pkl           # StandardScaler fitur perilaku
├── hybrid_stacking_model_clean.pkl     # Model Hybrid Stacking Ensemble
├── .gitignore                          # Pengecualian .venv dan __pycache__
└── README.md                           # Dokumentasi repositori
```

---

## 🔌 Endpoint API

### 1. `GET /health`

Cek status server dan artefak model.

```json
{
  "status": "online",
  "model_loaded": true,
  "architecture": "Hybrid Stacking Ensemble (LR + RF + XGBoost -> Meta LR)"
}
```

### 2. `POST /predict`

Klasifikasi akun buzzer dengan probabilitas dan detail fitur.

<details>
<summary><b>Contoh Request & Response</b></summary>

**Request:**

```json
{
  "text": "RT @promo_bot: WIN FREE IPHONE 16 NOW!! Click link in bio immediately!! #giveaway #free",
  "followers_count": 12,
  "friends_count": 4990,
  "statuses_count": 85000,
  "account_age_days": 30,
  "favourites_count": 0,
  "listed_count": 0,
  "verified": false
}
```

**Response:**

```json
{
  "prediction": 1,
  "label": "Buzzer",
  "prob_buzzer": 0.9942,
  "prob_non_buzzer": 0.0058,
  "cleaned_text": "rt win free iphone now click link in bio immediately",
  "behavior_features": {
    "followers_ratio": 0.0024,
    "tweet_freq": 2741.9355,
    "fav_per_tweet": 0.0,
    "listed_ratio": 0.0,
    "verified_flag": 0.0
  },
  "level_0_breakdown": {
    "Logistic Regression": { "prob_buzzer": 0.991, "prob_non_buzzer": 0.009 },
    "Random Forest": { "prob_buzzer": 0.9867, "prob_non_buzzer": 0.0133 },
    "XGBoost Classifier": { "prob_buzzer": 0.9985, "prob_non_buzzer": 0.0015 }
  }
}
```

</details>

---

## 🚀 Menjalankan & Deployment

### Lokal

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Buka Swagger UI di `http://localhost:8000/docs`.

### Render.com (Docker)

1. Hubungkan repositori ke **Web Service** di Render.com
2. Pilih **Runtime: Docker** dan paket **Free**
3. Tunggu build selesai, salin URL ke variabel `API_BASE_URL` di frontend

---

## 👨‍💻 Penulis

**Muhammad Miftah Faturohman Adi**  
NIM: `22.11.5027`  
Program Studi Informatika — **Universitas AMIKOM Yogyakarta**
