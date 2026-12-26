# LAPORAN AKHIR PROYEK SISTEM CERDAS

**Judul Proyek:** SkillPath v2: Sistem Prediksi Karir dan Rekomendasi Kursus Pelengkap Berbasis *Supervised Machine Learning* (*Decision Tree*, *Random Forest*, dan *Gradient Boosting*)  
**Metode Knowledge Base:** Learning (*Supervised Classification* & *Content-Based TF-IDF Recommendation*)  
**Kelompok:** 2 Mahasiswa (Sesi ke-15)

---

## Abstrak

Menentukan jalur karir yang sesuai dengan keahlian, minat, dan latar belakang pendidikan merupakan tantangan umum bagi mahasiswa maupun pencari kerja. Pada iterasi awal proyek, pendekatan *State-Space Searching* kurang tepat karena pengguna harus menentukan target karirnya sendiri sebelum sistem bekerja. Laporan ini menyajikan **SkillPath v2**, aplikasi web berbasis **Supervised Machine Learning** yang secara otomatis memprediksi domain dan profesi karir pengguna dari profil individu serta merekomendasikan kursus Coursera untuk menutup *skill gap*. Dataset utama *AI-based Career Recommendation System* dari Kaggle (200 baris mentah) terlebih dahulu melalui audit kualitas data yang menemukan kerusakan label siklik pada baris `CandidateID 101–200` (20 kelompok konflik; akurasi *Random Forest* dari data bersih hanya 12,0% pada blok tersebut). Setelah disaring menjadi **100 profil konsisten** (0 konflik label, 61 profil unik, 32 profesi spesifik dalam **8 domain karir**), tiga model berbasis pohon dievaluasi menggunakan *Stratified 5-Fold Cross-Validation* dan *Stratified Group 5-Fold CV*. **Random Forest** mencatat performa paling seimbang dengan akurasi Stratified **90,00% (±5,48%)**, Macro F1 **90,14%**, dan akurasi Grouped **71,01%**, mengungguli **Gradient Boosting** (90,00% Stratified; 59,94% Grouped) dan **Decision Tree** (88,00% Stratified; 59,33% Grouped). Pembersihan anomali terbukti meningkatkan akurasi Stratified sebesar **+35 hingga +47 poin persentase** dibanding data mentah. Hasil prediksi dipadukan dengan pencocokan **526 kursus Coursera terkurasi** menggunakan `TfidfVectorizer` dan *cosine similarity*. Seluruh **9 kasus uji `pytest`** (unit & integrasi UI Streamlit `AppTest`) lulus tanpa galat.

---

## Bab I: Pendahuluan

### 1.1 Latar Belakang & Posisi 4 Pilar Sistem Cerdas
Pada versi pertama proyek, *SkillPath* menerapkan algoritma *Searching* (*A\* Search*, *Beam Search*, *Dijkstra*, dan *BFS*) untuk menyusun urutan kursus menuju target profesi yang sudah dipilih pengguna. Dosen pembimbing memberikan masukan bahwa **metode *Searching* kurang sesuai untuk persoalan menentukan karir**, karena penentuan karir berbasis pola historis keahlian, minat, dan pendidikan merupakan masalah **klasifikasi dan pembelajaran pola (*Learning*)**.

Dari empat pilar Sistem Cerdas (*Searching, Reasoning, Planning, Learning*), versi **SkillPath v2 berfokus penuh pada pilar *Learning***:
- **Searching (v1):** Dihapus pada commit `537bf82` karena target profesi seharusnya diprediksi dari profil, bukan diasumsikan sejak awal.
- **Reasoning & Planning:** Tidak diimplementasikan sebagai mesin AI formal (perhitungan jam/biaya dan selisih *skill gap* adalah aturan deterministik biasa, sedangkan urutan kursus masih berupa *ranking* relevansi). Keduanya ditempatkan secara jujur sebagai pengembangan lanjutan (*Future Work*).

### 1.2 Rumusan Masalah
1. Bagaimana mengaudit dan membersihkan dataset publik Kaggle *AI-based Career Recommendation System* agar bebas dari anomali dan konflik label sebelum pelatihan model?
2. Bagaimana performa komparatif **Decision Tree**, **Random Forest**, dan **Gradient Boosting** dalam memprediksi domain karir baik pada evaluasi *Stratified 5-Fold CV* maupun *Grouped 5-Fold CV* tanpa kebocoran profil duplikat?
3. Bagaimana menghubungkan hasil prediksi karir dan *skill gap* pengguna ke katalog kursus Coursera nyata dalam antarmuka web Streamlit yang transparan dan mudah diaudit?

### 1.3 Batasan Masalah
- Dataset pelatihan terdiri atas 200 baris mentah (100 Data Latih Valid pasca-audit) dengan fitur `Age`, `Education` (`Bachelor's`/S1, `Master's`/S2, `PhD`/S3), `Skills`, dan `Interests`.
- Target klasifikasi utama dikelompokkan menjadi **8 domain karir** dari 32 profesi spesifik untuk menjaga keseimbangan kelas; pemeringkatan profesi spesifik di dalam domain tetap disajikan menggunakan *secondary Random Forest* dan skor kecocokan *skill/interest*.
- Atribut `estimated_hours` dan `cost_index` kursus Coursera diturunkan secara deterministik sebagaimana didokumentasikan pada `data/raw/SOURCES.md`.
- Arsip dataset `data_science_jobs.csv` dari v1 tetap disimpan di `data/raw/` sebagai referensi historis dan tidak dipakai pada pelatihan v2.

---

## Bab II: Tinjauan Pustaka

### 2.1 Supervised Machine Learning Berbasis Pohon
Algoritma berbasis pohon keputusan sangat efektif pada data tabular multi-label berdimensi sedang:
- **Decision Tree:** Membagi ruang fitur secara rekursif berdasarkan kriteria kemurnian (*Gini impurity*) sehingga menghasilkan aturan keputusan eksplisit yang mudah diinspeksi.
- **Random Forest (*Bagging Ensemble*):** Melatih sekumpulan pohon secara independen pada sampel bootstrap dan subset fitur acak untuk menekan *variance* dan risiko *overfitting*.
- **Gradient Boosting (*Boosting Ensemble*):** Membangun pohon dangkal secara berurutan di mana tiap pohon baru mengoreksi galat residual dari kombinasi pohon sebelumnya.

### 2.2 Representasi Multi-Label & TF-IDF (Scikit-learn)
Daftar `Skills` dan `Interests` yang dipisahkan tanda titik koma dikodekan menggunakan `MultiLabelBinarizer` (`scikit-learn`), sedangkan rekomendasi kursus Coursera mengandalkan `TfidfVectorizer` dan *cosine similarity* pada teks judul, tag keahlian, dan ringkasan silabus.

### 2.3 Posisi Komparatif terhadap *Neural Network Zoo*
Merujuk pada taksonomi *The Asimov Institute Neural Network Zoo* (`https://www.asimovinstitute.org/neural-network-zoo`), arsitektur jaringan saraf seperti *Multilayer Perceptron (MLP)* sangat kuat pada dataset berukuran besar dan berpola non-linear kontinu. Namun, pada dataset karir tabular berukuran kecil (**100 profil bersih dengan 122 fitur biner**), model **Tree Ensemble** (*Random Forest* & *Gradient Boosting*) lebih tepat dibandingkan MLP karena:
1. Risiko *overfitting* lebih rendah tanpa kebutuhan ratusan ribu baris data latih maupun *hyperparameter tuning* bobot yang rumit.
2. Menyediakan interpretabilitas langsung melalui *feature importance* dan aturan keputusan teks *Decision Tree*.
3. Tidak memerlukan penskalaan kompleks untuk fitur indikator biner (*sparse multi-hot*).

### 2.4 Pemetaan 5 Referensi Wajib Dosen
1. **`kaggle.com`:** Sumber dataset `career_recommendation.csv` dan `coursera_courses.csv`.
2. **`scikit-learn.org/stable/`:** Implementasi `MultiLabelBinarizer`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `TfidfVectorizer`, dan skema *cross-validation*.
3. **`asimovinstitute.org/neural-network-zoo`:** Landasan pemilihan *Tree Ensemble* dibanding arsitektur *Neural Network* murni pada data tabular kecil.
4. **`medium.com`:** Praktik audit kualitas data, *grouped cross-validation* untuk mencegah *data leakage*, dan pemodelan multi-label.
5. **`streamlit.io`:** Pembangunan antarmuka web interaktif, visualisasi Altair, dan panduan *deployment*.

---

## Bab III: Metodologi & Audit Kualitas Data

### 3.1 Temuan Audit Kritis pada Dataset Kaggle
Audit sistematis (`core/ml_pipeline.py` dan `notebooks/01_ml_career_pipeline_and_eval.ipynb`) terhadap 200 baris `career_recommendation.csv` mengungkap anomali struktural:
- **`CandidateID 1–100` (100 baris):** Seluruh pemetaan `(Skills, Interests) -> Recommended_Career` konsisten dengan **0 konflik label**, membentuk 61 profil unik, 80 keahlian unik, 38 minat unik, dan 32 profesi spesifik.
- **`CandidateID 101–200` (100 baris):** Terbentuk dari pengulangan siklik deterministik (`Education` berulang tiap 3 baris dengan kecocokan 100%, `Skills` tiap 20 baris, `Interests` tiap 10 baris) namun label `Recommended_Career` diacak sehingga menghasilkan **20 kelompok konflik** pada data mentah 200 baris. *Random Forest* yang dilatih pada 100 baris bersih hanya mencatat akurasi **12,0%** pada blok 101–200 (bahkan di bawah peluang tebakan mayoritas 16%).

Oleh karena itu, blok anomali `ID 101–200` disaring keluar agar model hanya mempelajari pola profesi yang valid.

### 3.2 Pengelompokan 8 Domain Karir
Ke-32 profesi spesifik dikelompokkan menjadi 8 domain karir yang semantik:
1. *AI & Machine Learning*
2. *Data & Analytics*
3. *Research & Science*
4. *Software Development*
5. *Infrastructure, Security & Embedded*
6. *Design & UX*
7. *Marketing & Content*
8. *Business & Management*

### 3.3 Skema Rekomendasi Kursus Pelengkap
Dari 3.522 kursus Coursera mentah, disaring baris dengan kesulitan terkalibrasi, rating `>= 4.0`, bebas tanda `?`, dan bebas duplikasi nama, lalu dipilih 75 kursus paling relevan per domain karir via TF-IDF menghasilkan **526 kursus unik**. Saat prediksi berlangsung, *query* disusun dengan memberi bobot 2x pada profesi spesifik dan *skill gap* pengguna, lalu diperingkatkan menggunakan `cosine_similarity + 0.03 * family_bonus + 0.01 * max(0, rating - 4.0)` serta disaring berdasarkan opsi gratis (`cost_index == 0`) dan batas durasi jam.

### 3.4 Desain Antarmuka Web ("Jembatan Profesional" & Pemisahan Penjelasan)
Antarmuka Streamlit (`app.py`, `core/ui_copy.py`) menerapkan pola bahasa **Jembatan Profesional** (istilah manusiawi disertai istilah teknis dalam kurung) dan memisahkan seluruh penjelasan konseptual ke dalam `st.expander(..., expanded=False)` serta tooltip `help="..."` agar tampilan hasil tetap ringkas dan tidak berantakan.

---

## Bab IV: Hasil Evaluasi, Pengujian, & Analisis

### 4.1 Perbandingan Performa Model (`docs/assets/ml_benchmark_results.csv`)

| Model | Stratified 5-Fold Acc | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | Grouped 5-Fold Acc | Grouped F1 (Macro) | Raw 200 Strat. Acc | Raw 200 Grouped Acc | Train (ms) | Predict (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision Tree** | 0,8800 (±0,1030) | 0,9031 | 0,8771 | 0,8711 | 0,8705 | 0,5933 (±0,1084) | 0,4939 | 0,4100 | 0,3050 | 1,24 | 0,13 |
| **Random Forest** | **0,9000 (±0,0548)** | **0,9474** | **0,9083** | **0,9014** | **0,8945** | **0,7101 (±0,1529)** | **0,6271** | 0,5500 | 0,4400 | 114,40 | 6,95 |
| **Gradient Boosting** | 0,9000 (±0,0837) | 0,9408 | 0,9021 | 0,8974 | 0,8939 | 0,5994 (±0,1886) | 0,5582 | 0,5400 | 0,4250 | 397,87 | 1,89 |

![Perbandingan Akurasi Model Pohon](assets/ml_benchmark_comparison.png)

![Dampak Pembersihan Data Raw vs Clean](assets/ml_raw_vs_clean.png)

### 4.2 Analisis Temuan Utama
1. **Keunggulan Generalisasi Random Forest:** Pada *Stratified 5-Fold CV*, ketiga model meraih akurasi tinggi (88%–90%). Namun, pada evaluasi ketat *Grouped 5-Fold CV* (seluruh kombinasi `(Skills, Interests)` duplikat dipisahkan antar-fold), **Random Forest unggul jauh (71,01%)** dibanding Decision Tree (59,33%) dan Gradient Boosting (59,94%). Hal ini membuktikan efek stabilisasi *bagging* pada dataset tabular kecil.
2. **Dampak Kritis Audit Data:** Membuang blok anomali siklik `ID 101–200` meningkatkan akurasi Stratified sebesar **+47,0 poin persentase** pada Decision Tree (41,0% → 88,0%), **+35,0 poin persentase** pada Random Forest (55,0% → 90,0%), dan **+36,0 poin persentase** pada Gradient Boosting (54,0% → 90,0%).
3. **Trade-off Kecepatan:** Decision Tree paling cepat (latih 1,24 ms; prediksi 0,13 ms) dan paling mudah dibaca aturannya, sedangkan Random Forest tetap sangat responsif untuk web interaktif (~6,95 ms per batch 100 baris).

### 4.3 Verifikasi Otomatis (`pytest`)
Seluruh **9 pengujian otomatis** pada `tests/test_ml_pipeline.py` dan `tests/test_app_ui.py` lulus (**9 passed in 2.51s**), mencakup:
- Verifikasi laporan audit (`raw=200`, `clean=100`, `clean_conflicts=0`, `noisy_half_acc < 0.25`).
- Validasi total *confusion matrix* (= 100) serta lonjakan akurasi >= 20% pasca-pembersihan untuk ketiga model.
- Invarian probabilitas (`sum ≈ 1.0`, rentang `[0, 1]`) dan kesesuaian domain prediksi pada 4 profil uji realistis.
- Pengujian UI end-to-end Streamlit (`AppTest`): *Empty State*, *Happy Path* 3 tab + 2 tombol unduhan, validasi profil kosong, dan *edge case* filter kursus terlalu ketat.

---

## Bab V: Kesimpulan & Pengembangan ke Depan

### 5.1 Kesimpulan
1. Pergeseran **SkillPath v2** dari *Searching* ke *Supervised Machine Learning* menjawab langsung masukan dosen: sistem kini menentukan domain dan profesi karir secara data-driven sekaligus merekomendasikan kursus Coursera untuk menutup *skill gap*.
2. Audit data membuktikan pentingnya verifikasi kualitas dataset publik sebelum pelatihan: membuang blok anomali siklik meningkatkan akurasi model hingga +47 poin persentase.
3. **Random Forest** dipilih sebagai model utama karena paling seimbang antara akurasi Stratified (90,0%), generalisasi Grouped CV (71,01%), dan stabilitas *feature importance*.

### 5.2 Pengembangan ke Depan
- Mengumpulkan dataset riwayat alumni/mahasiswa nyata berskala lebih besar (non-sintetis) untuk meningkatkan generalisasi ke 32 profesi spesifik secara langsung.
- Menguji perbandingan model **MLPClassifier** (*Neural Network*) dan **XGBoost/LightGBM** ketika jumlah sampel data sudah memadai.
- Menambahkan dukungan unggah CV (PDF) untuk ekstraksi otomatis *skills* pengguna.

---

## Daftar Pustaka
1. Asimov Institute. *The Neural Network Zoo*. `https://www.asimovinstitute.org/neural-network-zoo`
2. Pedregosa, F., dkk. *Scikit-learn: Machine Learning in Python*. `https://scikit-learn.org/stable/`
3. Kaggle. *AI-based Career Recommendation System* & *Coursera Course Dataset*. `https://www.kaggle.com/`
4. Medium Engineering Publications. *Multi-Label Classification, Feature Importance, and Grouped Cross-Validation in Python*. `https://medium.com/`
5. Streamlit Inc. *Streamlit Documentation & Community Cloud Deployment*. `https://streamlit.io/`
