# Product Requirements Document (PRD): SkillPath v2

**Versi Dokumen:** 2.0 (Migrasi ke Machine Learning)  
**Mata Kuliah:** Sistem Cerdas (Proyek Akhir, Sesi ke-15)  
**Metode AI Wajib:** Supervised Machine Learning — Klasifikasi Berbasis Pohon (*Decision Tree*, *Random Forest*, *Gradient Boosting*) + *Content-Based Course Recommender* (TF-IDF)  
**Platform Target:** Aplikasi Web Interaktif berbasis Python & Streamlit (Deployment: Streamlit Community Cloud)

---

## 1. Executive Summary & Alasan Revisi

Pada versi 1.0, **SkillPath** menerapkan *State-Space Search* (A\*, Beam Search, Dijkstra, BFS) yang mengharuskan pengguna memilih target profesi secara manual. Berdasarkan masukan dosen pembimbing bahwa metode *Searching* kurang tepat untuk tugas **menentukan/memprediksi karir**, versi 2.0 beralih ke paradigma **Supervised Learning**:

1. **Prediksi Karir (Core ML):** Model klasifikasi berbasis pohon mempelajari pola dari dataset Kaggle *AI-based Career Recommendation System* (`data/raw/career_recommendation.csv`) untuk memprediksi **Top-3 Domain Karir** (8 domain) beserta **profesi spesifik** (32 peran) dari profil pengguna (`Age`, `Education`, `Skills`, `Interests`).
2. **Analisis Skill Gap & Rekomendasi Kursus Pelengkap:** Berdasarkan karir hasil prediksi, sistem mengidentifikasi kesenjangan keahlian (*skill gap*) dan mencocokkan modul paling relevan dari katalog Coursera (`data/raw/coursera_courses.csv`) menggunakan `TfidfVectorizer` dan *cosine similarity*.
3. **Transparansi & Audit Data:** Antarmuka menampilkan penjelasan prediksi (*feature importance* lokal & global serta aturan teks *Decision Tree*), perbandingan performa 3 model (*Stratified* vs *Grouped 5-Fold CV*, *Confusion Matrix*), dan laporan audit anomali dataset mentah.

---

## 2. Spesifikasi Data & Pipeline Machine Learning

### 2.1 Audit & Pembersihan Dataset
- **Dataset Utama (`career_recommendation.csv`):** 200 baris mentah, 8 kolom. Audit mendeteksi bahwa baris `CandidateID 101–200` merupakan blok sintetis siklik dengan kerusakan label (20 kelompok konflik `(Skills, Interests) -> Recommended_Career`; RF dari 100 baris bersih hanya mencatat akurasi **12,0%** pada blok 101–200). Pelatihan akhir menggunakan **100 baris bersih** (`CandidateID 1–100`, 61 profil unik, 0 konflik label, 80 keahlian, 38 minat).
- **Dataset Pendukung (`coursera_courses.csv`):** 3.522 baris mentah disaring berdasarkan kesulitan terkalibrasi, rating `>= 4.0`, bebas duplikasi dan karakter `?`, lalu dipilih **526 kursus unik terkurasi** (75 tertinggi per domain karir via TF-IDF).

### 2.2 Feature Engineering & Model
- `Skills` & `Interests`: `MultiLabelBinarizer` (80 fitur keahlian + 38 fitur minat).
- `Education`: *one-hot encoding* (`Bachelor's`, `Master's`, `PhD`).
- `Age`: fitur numerik.
- **Total dimensi fitur:** 122 fitur.
- **Tiga Model Berbasis Pohon yang Dibandingkan (`core/ml_pipeline.py`):**
  1. `DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42)`
  2. `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)` (model bawaan utama)
  3. `GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, max_depth=3, random_state=42)`
- **Pemeringkatan Profesi Spesifik:** Kombinasi berbobot 50% probabilitas *secondary Random Forest* (32 kelas) + 50% rasio kecocokan *skills/interests* terhadap profil kanonik peran.

### 2.3 Metrik Evaluasi
Seluruh metrik dihitung otomatis di `core/ml_pipeline.py` dan diekspor ke `docs/assets/ml_benchmark_results.csv`:
- **Stratified 5-Fold CV:** Accuracy (`±std`), Precision (Macro), Recall (Macro), F1 (Macro & Weighted), dan *out-of-fold Confusion Matrix*.
- **Stratified Group 5-Fold CV:** Dikelompokkan berdasarkan `(Skills, Interests)` untuk mengukur generalisasi tanpa kebocoran duplikat profil.
- **Dampak Pembersihan Data:** Perbandingan akurasi *Raw 200* vs *Clean 100*.
- **Efisiensi Komputasi:** Waktu latih (`train_time_ms`) dan waktu prediksi (`predict_time_ms`).

---

## 3. Pemetaan 5 Referensi Wajib Dosen

| Referensi | Peran dalam SkillPath v2 | Bukti Implementasi |
| :--- | :--- | :--- |
| `https://www.kaggle.com/` | Sumber dataset prediksi karir (`career_recommendation.csv`) & katalog kursus (`coursera_courses.csv`). | `data/raw/SOURCES.md`, `notebooks/01_ml_career_pipeline_and_eval.ipynb` |
| `https://scikit-learn.org/stable/` | `MultiLabelBinarizer`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `TfidfVectorizer`, `StratifiedGroupKFold`, `export_text`. | `core/ml_pipeline.py`, `core/course_recommender.py` |
| `https://www.asimovinstitute.org/neural-network-zoo` | Landasan komparasi teoritis mengapa *Tree-Based Ensemble* dipilih dibanding arsitektur *Neural Network* (MLP/DNN) pada dataset tabular kecil (100 profil) demi interpretabilitas fitur dan ketahanan terhadap *overfitting*. | Bab II Laporan Akhir (`docs/LAPORAN_AKHIR.md`) |
| `https://medium.com/` | Rujukan praktik *feature engineering* multi-label, evaluasi *grouped cross-validation*, dan audit kebocoran data pada proyek ML. | Bab II–III Laporan Akhir |
| `https://streamlit.io/` | Kerangka aplikasi web interaktif, visualisasi Altair, pengelolaan *session state*, dan *deployment*. | `app.py`, `DESIGN.md` |

---

## 4. Spesifikasi Antarmuka & Pengujian
- **Sidebar Input:** Preset profil cepat, usia, pendidikan, multiselect keahlian & minat, pilihan model utama, filter kursus gratis & durasi maksimal.
- **3 Tab Utama:** (1) *Prediksi Karir & Kursus* (termasuk ekspor `.md` dan `.csv`), (2) *Interpretabilitas & Feature Importance* (fitur lokal aktif, Top-15 global, aturan *Decision Tree*), (3) *Benchmark & Audit Dataset* (tabel metrik, grafik CV & *Raw vs Clean*, *Confusion Matrix heatmap*, ringkasan audit).
- **Penanganan Edge Case:** *Empty state* informatif, validasi input kosong (0 skill & 0 minat), dan pesan pemulihan jika filter kursus terlalu ketat.
- **Uji Otomatis (`pytest`):** `tests/test_ml_pipeline.py` (audit, konvergensi & peningkatan akurasi pasca-pembersihan, invarian probabilitas, filter kursus) dan `tests/test_app_ui.py` (*end-to-end* `AppTest`).
