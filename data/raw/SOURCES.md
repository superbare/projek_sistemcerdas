# Sumber Dataset & Aturan Derivasi Knowledge Base

Dokumen ini mencatat asal-usul data mentah yang dipakai untuk membangun basis pengetahuan **SkillPath** beserta aturan deterministik untuk kolom turunan. Tidak ada angka atau atribut yang diklaim berasal dari sumber asli apabila kolom tersebut tidak tersedia di berkas mentah.

## 1. Dataset Mentah

1. **`coursera_courses.csv`**
   - **Asal:** Katalog *Coursera Course Dataset* (tersedia di Kaggle dan dicerminkan di repositori publik `MainakRepositor/Datasets`).
   - **Jumlah baris & kolom:** 3.522 baris, 7 kolom (`Course Name`, `University`, `Difficulty Level`, `Course Rating`, `Course URL`, `Course Description`, `Skills`).
   - **Penggunaan:** Sumber judul kursus asli, universitas penyelenggara, tingkat kesulitan, rating mahasiswa, tautan resmi Coursera, deskripsi silabus, dan tag keahlian mentah.

2. **`data_science_jobs.csv`**
   - **Asal:** Kumpulan lowongan kerja bidang data dan keamanan siber (`ananda-analytics/job-posting-analysis`, mengacu pada *Data Science & Analyst Job Postings* di Kaggle).
   - **Jumlah baris & kolom:** 270 baris, 5 kolom (`Unnamed: 0`, `Search`, `Position`, `Company`, `Description`).
   - **Distribusi kategori pencarian:** `cyber security` (105 lowongan), `data science` (105 lowongan), `data analyst` (60 lowongan).
   - **Penggunaan:** Sumber deskripsi kompetensi industri nyata untuk menghitung bobot relevansi TF-IDF antara keahlian kanonik, kursus, dan target profesi.

## 2. Aturan Derivasi Atribut Pencarian

Dataset `coursera_courses.csv` tidak menyediakan kolom durasi jam numerik maupun harga langganan. Agar fungsi biaya pada algoritma A* dan Beam Search dapat dievaluasi secara transparan dan reprodusibel tanpa mengarang angka mentah, dua atribut berikut diturunkan secara deterministik di `notebooks/01_data_curation_and_graph.ipynb`:

1. **`estimated_hours` (Estimasi Durasi Terstruktur, satuan jam):**
   - Diturunkan dari `Difficulty Level` dan panjang deskripsi silabus asli pada kolom `Course Description`:
     - Rumus: `6 + min(26, floor(jumlah_kata_deskripsi / 10)) + offset_kesulitan`.
     - Nilai `offset_kesulitan`: `Beginner = 0`, `Conversant = 1`, `Intermediate = 3`, `Advanced = 5`.
   - Nilai akhir berada pada rentang 6 hingga 37 jam dan selalu positif tegas (`> 0`).

2. **`access_tier` & `cost_index` (Indeks Biaya Relatif, skala 0 hingga 60):**
   - `Beginner` dan `Conversant` dipetakan ke tier `Gratis (Audit)` dengan `cost_index = 0` (mengikuti model akses audit gratis materi dasar).
   - `Intermediate` dipetakan ke tier `Sertifikat Menengah` dengan `cost_index = 40`.
   - `Advanced` dipetakan ke tier `Spesialisasi Lanjutan` dengan `cost_index = 60`.
   - Dalam perhitungan biaya mode *Jalur Termurah*, fungsi biaya menggunakan `cost_index + 0.01 * estimated_hours` agar modul gratis tetap memiliki bobot langkah positif sehingga pencarian A* bebas dari siklus biaya nol.
