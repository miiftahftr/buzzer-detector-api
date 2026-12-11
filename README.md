<div align="center">

# 🛡️ Buzzer Detector API

**REST API Klasifikasi Akun Buzzer Media Sosial Menggunakan Hybrid Stacking Ensemble Learning**

![Python](https://img.shields.io/badge/Python-3.13.18-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189FDD?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

_Purwarupa Sistem Tugas Akhir (Skripsi) — Program Studi Informatika, Universitas AMIKOM Yogyakarta_

</div>

---

## 📌 Ringkasan Proyek

**Buzzer Detector API** adalah layanan _backend_ berbasis **FastAPI** yang bertugas menjalankan pipeline prapemrosesan teks, rekayasa fitur perilaku (_behavior feature engineering_), hingga inferensi model **Hybrid Stacking Ensemble 2-Level** untuk mendeteksi akun buzzer pada platform media sosial X (Twitter).

Repositori ini dirancang terpisah (_decoupled architecture_) dari antarmuka pengguna ([`buzzer-detector-ui`](https://github.com/MiftahElfn/buzzer-detector-ui)) agar proses komputasi _machine learning_ terisolasi dengan baik di dalam kontainer Docker.

---

## 🧠 Arsitektur Model Hybrid Stacking (2-Level)

Model mengintegrasikan dua modalitas fitur menjadi vektor gabungan berdimensi **5.005 fitur** melalui penggabungan horizontal (`scipy.sparse.hstack`):

1. **5 Fitur Perilaku (_Behavior Features_):**
   - `followers_ratio` = $\frac{\text{followers\_count}}{\text{friends\_count} + 1}$
   - `tweet_freq` = $\frac{\text{statuses\_count}}{\text{account\_age\_days} + 1}$
   - `fav_per_tweet` = $\frac{\text{favourites\_count}}{\text{statuses\_count} + 1}$
   - `listed_ratio` = $\frac{\text{listed\_count}}{\text{followers\_count} + 1}$
   - `verified_flag` = $1$ jika terverifikasi, $0$ jika tidak
     _(Seluruh rasio dihitung dengan Laplace smoothing $+1$ dan distandarisasi menggunakan `StandardScaler`)._
2. **5.000 Fitur Teks (_TF-IDF_):**
   - Ekstraksi _unigram & bigram_ dari konten cuitan berbahasa Inggris yang telah melalui tahap _text cleaning_ (lowercase, penghapusan URL, mention, hashtag, dan karakter non-alfabet).

```mermaid
flowchart TD
    A[Input: Teks Cuitan & Metadata Profil] --> B1[Text Cleaning & TF-IDF 5.000 Fitur]
    A --> B2[5 Rasio Perilaku + StandardScaler]
    B1 --> C[Horizontal Stack: 5.005 Fitur Hybrid]
    B2 --> C
    C --> D1[Level-0: Logistic Regression]
    C --> D2[Level-0: Random Forest]
    C --> D3[Level-0: XGBoost Classifier]
    D1 -->|predict_proba| E[Level-1 Meta-Learner: Logistic Regression]
    D2 -->|predict_proba| E
    D3 -->|predict_proba| E
    E --> F[Output: Klasifikasi Kelas 0 Non-Buzzer / Kelas 1 Buzzer]
```

### 📊 Performa Evaluasi Uji Murni (`0% Account Overlap`)

| Metrik Evaluasi                   |    Skor    |
| :-------------------------------- | :--------: |
| **Akurasi Uji (_Test Accuracy_)** | **97,22%** |
| **ROC-AUC Score**                 | **0,9913** |
| **PR-AUC Score**                  | **0,9477** |
| **F1-Score (Kelas Buzzer)**       | **0,9282** |

---

## 📁 Struktur Repositori

```text
buzzer-detector-api/
├── Dockerfile                          # Konfigurasi container untuk deployment (Render)
├── requirements.txt                    # Daftar dependensi Python terkunci sesuai training
├── main.py                             # Aplikasi utama FastAPI (/health & /predict)
├── tfidf_vectorizer_clean.pkl          # Artefak TF-IDF Vectorizer terlatih
├── behavior_scaler_clean.pkl           # Artefak StandardScaler fitur perilaku
├── hybrid_stacking_model_clean.pkl     # Artefak model Hybrid Stacking Ensemble
├── .gitignore                          # Pengecualian .venv dan __pycache__
└── README.md                           # Dokumentasi repositori
```

---

## 🔌 Dokumentasi Endpoint API

### 1. `GET /health`

Mengecek status kesiapan server dan memastikan ketiga artefak `.pkl` telah termuat di memori.

```json
{
  "status": "online",
  "model_loaded": true,
  "architecture": "Hybrid Stacking Ensemble (LR + RF + XGBoost -> Meta LR)"
}
```

### 2. `POST /predict`

Menjalankan inferensi klasifikasi akun (`0` = Non-Buzzer, `1` = Buzzer) dan mengembalikan probabilitas Meta-Learner Level-1, rincian probabilitas 3 Base Learners Level-0, serta hasil perhitungan 5 fitur perilaku.

<details>
<summary><b>Lihat Contoh Request & Response JSON</b></summary>

**Request Body (`application/json`):**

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

**Response (`200 OK`):**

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

## 🚀 Panduan Menjalankan & Deployment

### 1. Menjalankan Secara Lokal

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Buka dokumentasi interaktif Swagger UI melalui `http://localhost:8000/docs`.

### 2. Deployment ke Render.com (Docker)

1. Hubungkan repositori ini ke layanan **Web Service** baru di [Render.com](https://render.com).
2. Pilih **Runtime: Docker** dan paket **Free**.
3. Tunggu hingga proses _build_ selesai dan status menjadi **Live**.
4. Salin URL layanan publik Anda ke variabel `API_BASE_URL` pada repositori _frontend_ (`script.js`).

---

## 👨‍💻 Penulis

**Muhammad Miftah Faturohman Adi**  
NIM: `22.11.5027`  
Program Studi Informatika — **Universitas AMIKOM Yogyakarta**
