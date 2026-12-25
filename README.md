# SkillPath v2: Prediksi Karir & Rekomendasi Kursus Berbasis Machine Learning

**SkillPath v2** adalah aplikasi web interaktif untuk proyek akhir mata kuliah **Sistem Cerdas** yang menerapkan metode **Supervised Machine Learning** (*Decision Tree*, *Random Forest*, dan *Gradient Boosting*) untuk memprediksi domain serta profesi karir paling cocok dari profil pengguna, dilanjutkan dengan rekomendasi kursus Coursera pelengkap berbasis **TF-IDF cosine similarity** untuk menutup *skill gap*.

---

## Ringkasan Sistem

- **Alasan Migrasi dari Searching ke Learning:** Sesuai masukan dosen pembimbing, penentuan karir berbasis profil pengguna lebih tepat diselesaikan dengan *Supervised Learning* (klasifikasi probabilistik) dibanding *State-Space Searching*.
- **Dataset & Audit Kualitas:**
  - `data/raw/career_recommendation.csv` (Kaggle *AI-based Career Recommendation System*): 200 baris mentah diaudit -> **100 profil konsisten** (`CandidateID 1–100`, 0 konflik label, 61 profil unik, 80 keahlian, 38 minat, 32 profesi spesifik dalam **8 domain karir**). Blok `CandidateID 101–200` dibuang karena terdeteksi sebagai pola siklik dengan kerusakan label (20 kelompok konflik; akurasi RF dari data bersih hanya 12,0%).
  - `data/raw/coursera_courses.csv` (Kaggle): 3.522 baris mentah dikurasi menjadi **526 kursus Coursera unik** untuk rekomendasi penutup *skill gap*.
- **Benchmark Model (Clean 100, 8 Domain Karir):**
  - **Random Forest (Model Utama):** Stratified 5-Fold Acc **90,0%** (`±5,5%`), Macro F1 **90,1%**, Grouped 5-Fold Acc **71,0%** (Raw 200 Acc: 55,0%).
  - **Gradient Boosting:** Stratified 5-Fold Acc **90,0%** (`±8,4%`), Macro F1 **89,7%**, Grouped 5-Fold Acc **59,9%** (Raw 200 Acc: 54,0%).
  - **Decision Tree:** Stratified 5-Fold Acc **88,0%** (`±10,3%`), Macro F1 **87,1%**, Grouped 5-Fold Acc **59,3%** (Raw 200 Acc: 41,0%).

---

## Struktur Direktori

```text
projek_sistemcerdas/
├── app.py                                     # Antarmuka web Streamlit (terpisah dari logika ML)
├── DESIGN.md                                  # Spesifikasi arah visual UI (palet, tipografi, aksesibilitas)
├── PRD.md                                     # Product Requirements Document SkillPath v2
├── README.md                                  # Panduan instalasi, pengujian, dan deployment
├── requirements.txt                           # Daftar dependensi Python
├── .streamlit/config.toml                     # Konfigurasi tema dasar Streamlit
├── core/
│   ├── ml_models.py                           # Dataclass audit, benchmark, prediksi, dan kursus
│   ├── ml_pipeline.py                         # Audit data, encoder, pelatihan & evaluasi 3 model pohon
│   ├── course_recommender.py                  # Kurasi katalog & rekomendasi kursus TF-IDF Coursera
│   └── ui_copy.py                             # Pusat teks UI & profil preset
├── data/
│   ├── raw/                                   # Dataset sumber Kaggle & dokumentasi audit (SOURCES.md)
│   └── processed/                             # Artefak terlatih (career_clean.csv, ml_bundle.joblib, json)
├── notebooks/
│   └── 01_ml_career_pipeline_and_eval.ipynb   # Notebook audit data, benchmark, & ekspor grafik
├── tests/
│   ├── test_ml_pipeline.py                    # Uji unit audit data, invariant probabilitas, & filter kursus
│   └── test_app_ui.py                         # Uji integrasi antarmuka Streamlit AppTest
└── docs/
    ├── assets/                                # Grafik PNG dan CSV hasil evaluasi model
    └── LAPORAN_AKHIR.md                       # Naskah laporan akhir akademik SkillPath v2
```

---

## Panduan Menjalankan Aplikasi Secara Lokal

1. **Siapkan virtual environment Python (disarankan Python 3.10+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2. **Pasang seluruh dependensi:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Latih ulang model & bangun katalog kursus (opsional, artefak sudah tersedia di `data/processed/`):**
   ```powershell
   python -m core.ml_pipeline
   python -m core.course_recommender
   ```
4. **Jalankan pengujian otomatis:**
   ```powershell
   python -m pytest -v tests/
   ```
5. **Jalankan aplikasi web Streamlit:**
   ```powershell
   streamlit run app.py
   ```
   Aplikasi terbuka di `http://localhost:8501`.

---

## Panduan Deployment ke Streamlit Community Cloud

1. Unggah isi repositori (termasuk `data/processed/`, `app.py`, `core/`, `.streamlit/config.toml`, dan `requirements.txt`) ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), klik **New app**, pilih repositori dan branch `main`, lalu isi *Main file path* dengan `app.py`.
3. Klik **Deploy** hingga instalasi dependensi selesai.
