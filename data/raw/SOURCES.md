# Sumber Dataset & Aturan Pemrosesan Knowledge Base (SkillPath v2)

Dokumen ini mencatat asal-usul dataset mentah yang digunakan oleh **SkillPath v2 (Machine Learning)** beserta aturan audit anomali dan derivasi fitur secara transparan dan reprodusibel.

## 1. Dataset Mentah

1. **`career_recommendation.csv`** (*AI-based Career Recommendation System*, Kaggle)
   - **Jumlah baris & kolom mentah:** 200 baris, 8 kolom (`CandidateID`, `Name`, `Age`, `Education`, `Skills`, `Interests`, `Recommended_Career`, `Recommendation_Score`).
   - **Audit Kualitas & Pembersihan Anomali:**
     - **Baris bersih (`CandidateID 1–100`, 100 baris):** Memuat 61 kombinasi unik `(Skills, Interests)`, 80 keahlian unik, 38 minat unik, 32 profesi spesifik yang dikelompokkan ke **8 domain karir**, dengan **0 konflik label** (`(Skills, Interests) -> Recommended_Career`).
     - **Blok anomali (`CandidateID 101–200`, 100 baris):** Mengandung pola sintetis siklik yang mengalami kerusakan label (*label corruption*): `Education` berulang setiap 3 baris, `Skills` setiap 20 baris, `Interests` setiap 10 baris, sementara label `Recommended_Career` saling bertentangan (20 kelompok konflik pada data mentah 200 baris). Model *Random Forest* yang dilatih pada 100 baris bersih hanya meraih akurasi **12,0%** pada blok 101–200, sehingga blok ini dibuang dari pelatihan akhir.
   - **Penggunaan:** Dataset pelatihan dan evaluasi model klasifikasi *Decision Tree*, *Random Forest*, dan *Gradient Boosting* untuk memprediksi domain dan profesi karir pengguna.

2. **`coursera_courses.csv`** (*Coursera Course Dataset*, Kaggle)
   - **Jumlah baris & kolom mentah:** 3.522 baris, 7 kolom (`Course Name`, `University`, `Difficulty Level`, `Course Rating`, `Course URL`, `Course Description`, `Skills`).
   - **Penyaringan & Kurasi:** Disaring pada tingkat kesulitan terkalibrasi (`Beginner`, `Conversant`, `Intermediate`, `Advanced`), rating numerik `>= 4.0`, bebas cacat karakter `?`, dan bebas duplikasi nama, lalu dipilih 75 kursus paling relevan per domain karir via TF-IDF *cosine similarity* menghasilkan **526 kursus unik terkurasi** (`data/processed/coursera_catalog_ml.json`).
   - **Penggunaan:** Sumber rekomendasi kursus pelengkap untuk menutup *skill gap* pengguna sesuai karir hasil prediksi model ML.

3. **`data_science_jobs.csv`** (*Data Science & Cyber Security Job Postings*, Kaggle)
   - Disimpan sebagai arsip dataset dari iterasi **SkillPath v1** dan tidak dipakai pada pipeline pelatihan klasifikasi karir **SkillPath v2**.

## 2. Aturan Derivasi Atribut Kursus

Dataset `coursera_courses.csv` tidak menyediakan kolom durasi jam numerik maupun harga langganan. Dua atribut berikut diturunkan secara deterministik di `core/course_recommender.py`:

1. **`estimated_hours` (Estimasi Durasi Terstruktur, satuan jam):**
   - `6 + min(26, floor(jumlah_kata_deskripsi / 10)) + offset_kesulitan`
   - Nilai `offset_kesulitan`: `Beginner = 0`, `Conversant = 1`, `Intermediate = 3`, `Advanced = 5`.
2. **`access_tier` & `cost_index` (Indeks Biaya Relatif, skala 0–60):**
   - `Beginner` dan `Conversant` -> `Gratis (Audit)` (`0`)
   - `Intermediate` -> `Sertifikat Menengah` (`40`)
   - `Advanced` -> `Spesialisasi Lanjutan` (`60`)
