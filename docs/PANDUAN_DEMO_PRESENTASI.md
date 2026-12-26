# Panduan Demo & Presentasi 2 Orang — SkillPath v2 (Supervised Machine Learning)

Dokumen ini menjadi panduan operasional untuk menjalankan dan mempresentasikan **SkillPath v2** (*Random Forest*, *Gradient Boosting*, *Decision Tree*, serta *TF-IDF & Cosine Similarity*) secara berimbang oleh **2 Orang**.

---

## 1. Notes Kecil Panah-Panah (`→`) — Pegangan Saku

### Pegangan Saku Presenter 1 (Produk, Judul & Demo Fungsional)
- Salam & judul resmi → *"SkillPath v2: Sistem Prediksi Karir dan Rekomendasi Kursus Pelengkap Berbasis Supervised Machine Learning"* → sebut metode spesifik: **Random Forest** + **TF-IDF & Cosine Similarity**
- Alasan migrasi → v1 (*Searching*) dihapus di `537bf82` → v2 fokus penuh di pilar **Learning** (*Reasoning* & *Planning* = *Future Work*)
- Layar awal (`Mulai Pemetaan Karir`) → tunjukkan **100 Data Latih Valid** (`CandidateID 1–100`, 61 profil unik, 0 konflik), **8 domain**, **526 kursus Coursera** → klik expander `Sumber Data` bila ditanya
- Kasus A (Preset ideal) → pilih **`Calon Data Scientist / Analyst`** → klik **`Prediksi Karir & Rekomendasi`** → baca 4 KPI → Tab 1 (Top-3 Domain, Profesi Spesifik, *Skill Gap*, 6 kursus, klik expander `TF-IDF`, tombol unduh `.md`/`.csv`)
- Kasus B (Variasi profil) → ganti preset ke **`Calon Software / Web Developer`** atau ubah skill/minat manual → tunjukkan hasil berubah dinamis
- Kasus C (Ganti model & *edge case*) → ganti ke **`Gradient Boosting`** / **`Decision Tree`** → uji filter ekstrem (`Hanya Kursus Gratis` + durasi `6` jam) → buka Tab 2 (`Faktor Penentu`) & Tab 3 (`Benchmark & Audit`, klik expander `Stratified 90,0% vs Grouped 71,0%`) → transisi ke Presenter 2

### Pegangan Saku Presenter 2 (Kode, Metode Learning & Pengujian)
- Buka `app.py` (`L190`, `L390`, `L482`, `L505`) → jelaskan alur `streamlit run app.py` → cache `ml_bundle.joblib` → inferensi → `CourseRecommender`
- Buka `core/ml_pipeline.py` → `clean_career_dataset` (`L212`: buang `ID 101–200` karena 20 konflik label & akurasi RF 12,0%) → `CareerFeatureEncoder` (`L129`: `MultiLabelBinarizer` 80 skills + 38 interests + Education S1–S3 + Age)
- Jelaskan `train_and_evaluate_all` (`L292`): **Random Forest 90,00% Stratified / 71,01% Grouped**, **Gradient Boosting 90,00% / 59,94%**, **Decision Tree 88,00% / 59,33%**
- Buka `CareerPredictor.predict` (`L498`) → probabilitas domain + skor gabungan sub-role + *skill gap*
- Buka `core/course_recommender.py` (`L50`, `L135`) → `TfidfVectorizer` + `cosine_similarity` + bonus domain/rating → tutup dengan `python3 -m pytest -v` (**9/9 PASS**)

---

## 2. Alur Presentasi 1 — Produk, Judul & Demo Fungsional (±5–6 Menit)

1. **Pembukaan:** Perkenalkan judul resmi proyek (*SkillPath v2: Sistem Prediksi Karir dan Rekomendasi Kursus Pelengkap Berbasis Supervised Machine Learning*), jelaskan bahwa proyek berfokus penuh pada pilar **Learning** (*Searching* v1 dihapus; *Reasoning/Planning* menjadi *Future Work*), dan target penggunanya mencakup lulusan maupun mahasiswa tingkat akhir (mengikuti data `Bachelor's`/S1, `Master's`/S2, `PhD`/S3).
2. **Langkah 1 (Layar Awal — `[FITUR 1]`):** Tunjukkan tampilan `Mulai Pemetaan Karir` yang bersih dengan **100 Data Latih Valid**, **8 domain karir**, dan **526 kursus Coursera**. *(Jika ditanya sumber data, klik `st.expander("Lihat Penjelasan: Sumber Data & Audit Kualitas")` di `app.py:345`.)*
3. **Langkah 2 (Kasus A: Preset Ideal — `[FITUR 2]`, `[FITUR 3]`):** Pilih **`Calon Data Scientist / Analyst`** di sidebar (`app.py:410`), biarkan model **`Random Forest`**, klik **`Prediksi Karir & Rekomendasi`**.
4. **Langkah 3 (Baca Tab 1 — `[FITUR 4]`–`[FITUR 7]`, `[FITUR 10]`):** Sorot 4 KPI atas (`app.py:519`), grafik Top-3 Domain (`app.py:548`), tabel profesi spesifik, tag *Skill Gap* (`app.py:586`), dan 6 kartu kursus (`app.py:349`). Klik 1 expander kursus (`app.py:382`) dan expander cara hitung skor TF-IDF (`app.py:623`), lalu tunjukkan tombol unduh `.md` dan `.csv` (`app.py:239`).
5. **Langkah 4 (Kasus B: Uji Variasi Profil):** Ganti preset ke **`Calon Software / Web Developer`** (atau ubah keahlian/minat secara manual) dan klik prediksi untuk menunjukkan perubahan domain serta rekomendasi kursus.
6. **Langkah 5 (Kasus C: Ganti Model & *Edge Case* + Tab 2 — `[FITUR 8]`):** Ganti model ke **`Gradient Boosting`** atau **`Decision Tree`**, lalu uji *edge case* (centang `Hanya Kursus Gratis` + geser durasi ke `6` jam, atau hapus semua skill/minat untuk menunjukkan pesan validasi). Buka **Tab 2** (`app.py:650`) untuk menunjukkan grafik *Feature Importance* dan aturan *Decision Tree* (`app.py:692`).
7. **Langkah 6 (Tab 3: Benchmark & Audit — `[FITUR 9]`):** Buka **Tab 3** (`app.py:696`), tunjukkan tabel benchmark 3 model, *Confusion Matrix*, dan audit 200→100 baris. Klik expander `Stratified (90,0%) vs Grouped (71,0%)` (`app.py:767`) bila ditanya dosen. Tutup dengan transisi ke Presenter 2: *"Selanjutnya, rekan saya akan membedah implementasi kode dan metode Machine Learning di balik aplikasi ini."*

---

## 3. Alur Presentasi 2 — Kode & Metode Learning (±5–6 Menit)

1. **Tahap 1 (`app.py:190`, `L390`):** Tunjukkan `@st.cache_resource` memuat `ml_bundle.joblib` dan `coursera_catalog_ml.json` sekali di awal.
2. **Tahap 2 (`core/ml_pipeline.py:212`):** Jelaskan `clean_career_dataset` membuang `CandidateID 101–200` (20 konflik label; akurasi RF hanya 12,0%).
3. **Tahap 3 (`core/ml_pipeline.py:129`):** Jelaskan `CareerFeatureEncoder` mengubah `Skills` (80), `Interests` (38), `Education` (S1–S3), dan `Age` menjadi matriks fitur biner.
4. **Tahap 4 (`core/ml_pipeline.py:292`):** Jelaskan `train_and_evaluate_all` membandingkan 3 model pada *Stratified 5-Fold CV* dan *Grouped 5-Fold CV*.
5. **Tahap 5 (`core/ml_pipeline.py:498`):** Jelaskan `CareerPredictor.predict` menghitung probabilitas 8 domain, skor sub-role, dan *Skill Gap*.
6. **Tahap 6 (`core/course_recommender.py:50`, `L135` + `pytest`):** Jelaskan `TfidfVectorizer` + `cosine_similarity` + bonus domain/rating, lalu tunjukkan hasil `python3 -m pytest -v` (**9/9 PASS**).

### Tabel Peta Fitur (`file:line` Aktual)
| No | Nama Fitur | Tag Komentar `#` / Expander | File | Baris |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Empty State & Ringkasan Dataset | `# [FITUR 1 - ...]` + `st.expander` Sumber Data | `app.py` | 301–347 (`L345`) |
| 2 | Contoh Profil Cepat (Preset) | `# [FITUR 2 - Profil Cepat (Preset)]` | `app.py` | 410–417 |
| 3 | Input Profil & Parameter Model | `# [FITUR 3 - Input Profil & Parameter Model]` | `app.py` | 418–470 |
| 4 | Ringkasan KPI Prediksi | `# [FITUR 4 - Ringkasan KPI Prediksi]` | `app.py` | 519–544 |
| 5 | Top-3 Domain & Profesi Spesifik | `# [FITUR 5 - Top-3 Domain Karir ...]` | `app.py` | 548–585 |
| 6 | Analisis Kecocokan & Skill Gap | `# [FITUR 6 - Analisis Kecocokan ...]` | `app.py` | 586–605 |
| 7 | Rekomendasi Kursus Coursera | `# [FITUR 7 - ...]` + `st.expander` Kursus & TF-IDF | `app.py` | 349–388 (`L382`), 607–630 (`L623`) |
| 8 | Faktor Penentu (Feature Importance) | `# [FITUR 8 - ...]` + 2 `st.expander` | `app.py` | 650–695 (`L686`, `L692`) |
| 9 | Benchmark & Audit Dataset | `# [FITUR 9 - ...]` + 2 `st.expander` | `app.py` | 696–827 (`L767`, `L818`) |
| 10 | Ekspor Laporan Markdown & CSV | `# [FITUR 10 - Ekspor Laporan Markdown & CSV]` | `app.py` | 239–298, 632–648 |

### Tabel Peta Metode Learning (`file:line` + Cell Notebook)
| Tahap | Metode / Algoritma | Fungsi / Kelas | File | Baris | Cell Notebook |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pemuatan Dataset | CSV Kaggle (`career_recommendation.csv`, `coursera_courses.csv`) | `DEFAULT_RAW_CAREER_CSV`, `DEFAULT_RAW_COURSERA_CSV` | `core/ml_pipeline.py`, `core/course_recommender.py` | 108–111, 37–39 | Cell 1, Cell 3 |
| Audit & Cleaning Data | Filter `CandidateID <= 100`, cek konflik label & uji RF | `clean_career_dataset` | `core/ml_pipeline.py` | 212–264 | Cell 4 |
| Feature Encoding | `MultiLabelBinarizer` (80 skills + 38 interests) + Education + Age | `CareerFeatureEncoder` | `core/ml_pipeline.py` | 129–204 | Cell 6 |
| Training & CV | `DecisionTree`, `RandomForest`, `GradientBoosting` + Stratified & Grouped CV | `train_and_evaluate_all` | `core/ml_pipeline.py` | 292–495 | Cell 6, 8, 9 |
| Inferensi Prediksi | Muat `ml_bundle.joblib`, probabilitas domain, sub-role, skill gap | `CareerPredictor.predict` | `core/ml_pipeline.py` | 498–646 | Cell 11 |
| Rekomendasi Kursus | `TfidfVectorizer` + `cosine_similarity` + bonus domain/rating | `build_coursera_catalog`, `CourseRecommender.recommend` | `core/course_recommender.py` | 50–132, 135–227 | - |

---

## 4. Bank Q&A Cepat Dosen
1. **Mengapa Random Forest (90,00%) dipilih dibanding Gradient Boosting (90,00%)?** Karena pada *Grouped 5-Fold CV* (anti-duplikat), Random Forest jauh lebih unggul (**71,01%** vs **59,94%**) sehingga lebih tahan *overfitting* pada 100 data latih.
2. **Apa beda 100 Data Latih Valid vs 61 profil unik?** Ada 100 baris konsisten (`ID 1–100`), namun beberapa baris memiliki kombinasi `(Skills, Interests)` yang sama sehingga uniknya berjumlah 61.
3. **Apa peran `data_science_jobs.csv`?** Hanya arsip historis v1, tidak dipakai di pelatihan v2.

---

## 5. Perintah Terminal macOS
```bash
python3 -m pytest -v
python3 -m streamlit run app.py
```
