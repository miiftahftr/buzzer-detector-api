# Buzzer Detector API — Hybrid Stacking Ensemble Learning

Backend REST API berbasis **FastAPI** untuk melakukan inferensi klasifikasi akun buzzer pada media sosial X (Twitter) menggunakan arsitektur **Hybrid Stacking Ensemble 2-Level**. Repositori ini merupakan bagian dari purwarupa sistem tugas akhir (skripsi) Program Studi Informatika, Universitas AMIKOM Yogyakarta.

## Arsitektur Sistem

Sistem menggabungkan dua modalitas fitur menjadi vektor hybrid berdimensi **5.005 fitur**:

- **5 Fitur Perilaku (_Behavior Features_):** `followers_ratio`, `tweet_freq`, `fav_per_tweet`, `listed_ratio`, dan `verified_flag` yang dihitung menggunakan _Laplace smoothing (+1)_ serta distandarisasi dengan `StandardScaler`.
- **5.000 Fitur Teks (_TF-IDF_):** Representasi _unigram & bigram_ dari konten cuitan berbahasa Inggris yang telah melalui tahap _text cleaning_.

### Model Klasifikasi (2-Level Stacking)

- **Level-0 (_Base Learners_):**
  1. `Logistic Regression`
  2. `Random Forest Classifier`
  3. `XGBoost Classifier`
- **Level-1 (_Meta-Learner_):**
  - `Logistic Regression` (mengagregasi keluaran probabilitas `predict_proba` dari ketiga model Level-0).

## Struktur Repositori

```text
buzzer-detector-api/
├── Dockerfile                          # Konfigurasi container untuk deployment (Render)
├── requirements.txt                    # Daftar dependensi Python terkunci
├── main.py                             # Aplikasi utama FastAPI & pipeline inferensi
├── tfidf_vectorizer_clean.pkl          # Artefak TF-IDF Vectorizer terlatih
├── behavior_scaler_clean.pkl           # Artefak StandardScaler fitur perilaku
├── hybrid_stacking_model_clean.pkl     # Artefak model Hybrid Stacking Ensemble
└── README.md                           # Dokumentasi repositori
```
