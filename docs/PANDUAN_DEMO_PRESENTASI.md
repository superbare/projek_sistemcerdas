# Panduan Demo Langsung & Presentasi Aplikasi (SkillPath v2 — Supervised Machine Learning)

Dokumen ini menjadi panduan operasional untuk menjalankan, mendemonstrasikan, dan menjelaskan **SkillPath v2** menggunakan **Supervised Machine Learning** (*Decision Tree*, *Random Forest*, dan *Gradient Boosting*) serta rekomendasi kursus **TF-IDF *cosine similarity***.

---

## 1. Narasi Singkat Alur Proyek
1. **Latar Belakang:** Pada iterasi awal (v1), sistem memakai *Searching* yang mewajibkan pengguna memilih target profesi sendiri. Sesuai masukan dosen, penentuan karir berbasis profil historis lebih tepat menggunakan **Supervised Machine Learning** (*Learning*).
2. **Audit Data Kaggle:** Dari 200 baris mentah `career_recommendation.csv`, audit menemukan blok `CandidateID 101–200` merupakan pola siklik dengan kerusakan label (20 kelompok konflik; akurasi RF dari data bersih hanya 12,0%). Blok tersebut dibuang sehingga tersisa **100 profil konsisten** (0 konflik, 61 profil unik, 80 *skills*, 38 *interests*, 32 profesi dalam **8 domain karir**).
3. **Evaluasi Model:** **Random Forest** meraih performa paling seimbang (**90,00%** Stratified 5-Fold Acc; **90,14%** Macro F1; **71,01%** Grouped 5-Fold Acc), mengungguli Gradient Boosting (90,00% Stratified; 59,94% Grouped) dan Decision Tree (88,00% Stratified; 59,33% Grouped).
4. **Rekomendasi Kursus:** *Skill gap* pengguna dicocokkan ke **526 kursus Coursera terkurasi** menggunakan `TfidfVectorizer` + *cosine similarity*.

---

## 2. Perintah Terminal macOS
```bash
# 1. Jalankan seluruh pengujian otomatis (9/9 PASS)
python3 -m pytest -v

# 2. Jalankan aplikasi web Streamlit
python3 -m streamlit run app.py
```
Aplikasi terbuka di `http://localhost:8501`.

---

## 3. Skenario Demo Langkah demi Langkah (3–4 Menit)

### Langkah 1: Kondisi Awal (*Empty State*) — `[FITUR 1]`
- **Aksi:** Tunjukkan halaman awal sebelum tombol ditekan.
- **Poin Lisan:** Jelaskan cakupan dataset bersih (`100 profil`, `8 domain karir`, `526 kursus Coursera`).

### Langkah 2: Input Profil & Prediksi (*Happy Path*) — `[FITUR 2]`, `[FITUR 3]`, `[ALUR DEMO - STEP 3 & 4]`
- **Aksi:** Di sidebar kiri, pilih Preset **`Calon Data Scientist / Analyst`** (otomatis mengisi Usia `25`, Pendidikan `Bachelor's`, Skills `Python, SQL, Data Analysis, Statistics`, Interests `Data Science, Analytics`), biarkan model **`Random Forest`**, lalu klik **`Prediksi Karir & Rekomendasi`**.
- **Poin Lisan:** Sorot 4 KPI atas (`[FITUR 4]`): Domain Karir Teratas (`Data & Analytics` / `AI & Machine Learning`), Profesi Spesifik, Kesiapan Skill (`cocok` vs `skill gap`), dan Akurasi CV model aktif (`90.0%`).

### Langkah 3: Analisis Karir, *Skill Gap*, & Kursus — `[FITUR 5]`, `[FITUR 6]`, `[FITUR 7]`, `[FITUR 10]`
- **Aksi:** Di Tab 1 (`Prediksi Karir & Kursus`), tunjukkan grafik probabilitas Top-3 Domain Karir, tabel peringkat profesi spesifik, tag *skill* cocok vs *skill gap*, serta 6 kartu rekomendasi kursus Coursera (buka 1 expander). Tunjukkan tombol **`Unduh Laporan Karir (.md)`** dan **`Unduh Rekomendasi Kursus (.csv)`**.

### Langkah 4: Interpretabilitas Model — `[FITUR 8]`
- **Aksi:** Buka Tab 2 (`Interpretabilitas & Feature Importance`).
- **Poin Lisan:** Jelaskan bahwa model tidak bekerja sebagai *black box*: sistem menampilkan *feature importance* dari profil aktif pengguna, Top-15 fitur global, dan expander **Aturan Keputusan Decision Tree**.

### Langkah 5: Benchmark & Audit Dataset — `[FITUR 9]`
- **Aksi:** Buka Tab 3 (`Benchmark & Audit Dataset`).
- **Poin Lisan:** Tunjukkan perbandingan 3 model, grafik *Stratified vs Grouped CV* (jelaskan gap 90,0% vs 71,0% akibat 61 profil unik), grafik *Raw vs Clean*, *Confusion Matrix*, serta ringkasan audit 200 → 100 baris.

### Langkah 6: Uji *Edge Case* — `[FITUR 3]` & Validasi Input
- **Aksi:** Centang **`Hanya Kursus Gratis (Audit)`** dan geser **`Batas Maksimal Durasi Kursus (Jam)`** ke **`6`**, lalu klik prediksi untuk menunjukkan pesan peringatan filter kursus. Terakhir klik **`Reset ke Kondisi Awal`**.

---

## 4. Total Fitur Aktif & Tabel Peta Fitur (`file:line`)

Aplikasi Streamlit memiliki **10 fitur aktif** yang terverifikasi pada kode:

| No | Nama Fitur | Fungsi Singkat | Tag Komentar `#` | File | Baris |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Empty State & Ringkasan Dataset | Menampilkan panduan awal dan tabel 8 domain karir | `# [FITUR 1 - Empty State & Ringkasan Dataset]` | `app.py` | 301–331 |
| 2 | Profil Cepat (Preset) | Mengisi otomatis usia, pendidikan, skill, dan minat | `# [FITUR 2 - Profil Cepat (Preset)]` | `app.py` | 395–401 |
| 3 | Input Profil & Parameter Model | Slider usia, pendidikan, multiselect skill/minat, pilih model, filter kursus | `# [FITUR 3 - Input Profil & Parameter Model]` | `app.py` | 402–450 |
| 4 | Ringkasan KPI Prediksi | Menampilkan 4 metrik utama hasil klasifikasi & kesiapan skill | `# [FITUR 4 - Ringkasan KPI Prediksi]` | `app.py` | 497–511 |
| 5 | Top-3 Domain & Peringkat Profesi | Grafik probabilitas Top-3 domain & tabel skor sub-role | `# [FITUR 5 - Top-3 Domain Karir & Peringkat Profesi Spesifik]` | `app.py` | 515–551 |
| 6 | Analisis Kecocokan & Skill Gap | Menampilkan tag skill cocok dan skill gap utama | `# [FITUR 6 - Analisis Kecocokan & Kesenjangan Skill]` | `app.py` | 553–571 |
| 7 | Rekomendasi Kursus Coursera | Menampilkan kartu kursus penutup skill gap + expander silabus | `# [FITUR 7 - Rekomendasi Kursus Coursera]` | `app.py` | 334–372, 574–593 |
| 8 | Interpretabilitas & Feature Importance | Grafik bobot fitur aktif, Top-15 global, & aturan Decision Tree | `# [FITUR 8 - Interpretabilitas & Feature Importance]` | `app.py` | 613–654 |
| 9 | Benchmark & Audit Dataset | Tabel & grafik 3 model, Confusion Matrix, & audit 200→100 baris | `# [FITUR 9 - Benchmark & Audit Dataset]` | `app.py` | 656–782 |
| 10 | Ekspor Laporan Markdown & CSV | Mengunduh ringkasan karir (`.md`) dan daftar kursus (`.csv`) | `# [FITUR 10 - Ekspor Laporan Markdown & CSV]` | `app.py` | 239–298, 595–611 |

---

## 5. Tabel Peta Metode Learning (`file:line` + Cell Notebook)

| Tahap | Metode / Algoritma | Fungsi / Kelas | File | Baris | Cell Notebook |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pemuatan Dataset | CSV Kaggle (`career_recommendation.csv`, `coursera_courses.csv`) | `DEFAULT_RAW_CAREER_CSV`, `DEFAULT_RAW_COURSERA_CSV` | `core/ml_pipeline.py`, `core/course_recommender.py` | 108–111, 37–39 | Cell 1, Cell 3 |
| Audit & Cleaning Data | Filter `CandidateID <= 100`, cek konflik label & uji RF pada blok 101–200 | `clean_career_dataset` | `core/ml_pipeline.py` | 212–264 | Cell 4 |
| Feature Encoding | `MultiLabelBinarizer` (80 skills + 38 interests) + one-hot Education + Age | `CareerFeatureEncoder` | `core/ml_pipeline.py` | 129–204 | Cell 6 |
| Training & Evaluasi CV | `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier` + Stratified & Grouped 5-Fold CV | `train_and_evaluate_all` | `core/ml_pipeline.py` | 292–495 | Cell 6, Cell 8, Cell 9 |
| Inferensi Prediksi | Muat `ml_bundle.joblib`, hitung probabilitas domain, skor sub-role, & skill gap | `CareerPredictor.predict` | `core/ml_pipeline.py` | 498–646 | Cell 11 |
| Kurasi & Rekomendasi Kursus | `TfidfVectorizer` + `cosine_similarity` + aturan jam & biaya | `build_coursera_catalog`, `CourseRecommender.recommend` | `core/course_recommender.py` | 50–132, 135–227 | - |

---

## 6. Contekan Q&A Dosen Penguji (Metode Learning)
1. **Mengapa akurasi Stratified 90,0% tetapi Grouped 5-Fold CV turun ke 71,0%?**  
   Karena pada 100 baris bersih terdapat 61 kombinasi `(Skills, Interests)` unik (ada profil berulang). *Stratified CV* mengizinkan profil identik muncul di *train* dan *test*, sedangkan *Grouped CV* memisahkan seluruh profil identik antar-fold sehingga mengukur generalisasi ke kombinasi profil yang benar-benar baru.
2. **Mengapa blok `CandidateID 101–200` dibuang?**  
   Audit membuktikan blok 101–200 adalah pola siklik dengan kerusakan label (20 kelompok konflik; RF dari data bersih hanya mendapat akurasi 12,0% pada blok tersebut). Membuangnya menaikkan akurasi model sebesar +35 hingga +47 poin persentase.
3. **Apa beda peran Random Forest dan TF-IDF di aplikasi ini?**  
   **Random Forest** memprediksi **domain & profesi karir** dari fitur profil pengguna (`Age`, `Education`, `Skills`, `Interests`). **TF-IDF *cosine similarity*** dipakai setelahnya oleh `CourseRecommender` untuk mencocokkan *skill gap* ke **526 kursus Coursera**.

---

## 7. Antisipasi Kendala Teknis
- Jika `streamlit run app.py` lambat di awal, tunggu 2–3 detik karena `@st.cache_resource` sedang memuat `ml_bundle.joblib` dan membangun matriks TF-IDF sekali di memori.
- Jika muncul error versi `scikit-learn` saat memuat `ml_bundle.joblib`, jalankan `python3 -m core.ml_pipeline` untuk mengompilasi ulang bundle di lingkungan lokal.
