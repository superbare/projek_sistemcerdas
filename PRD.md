# Product Requirements Document (PRD): SkillPath

**Versi Dokumen:** 1.0  
**Mata Kuliah:** Sistem Cerdas (Proyek Akhir, Sesi ke-15)  
**Metode AI Wajib:** Searching (Informed Search: A* Search, Beam Search, dan pembanding Uninformed BFS / Dijkstra)  
**Platform Target:** Aplikasi Web Interaktif berbasis Python & Streamlit (Deployment: Streamlit Community Cloud)  
**Pola Kerja Tim:** 2 Orang (Lead Builder terpusat pada arsitektur & implementasi inti; Rekan Kelompok pada QA, proofreading, penyesuaian redaksi UI, dan presentasi berimbang)

---

## 1. Executive Summary, Latar Belakang Masalah, Maksud & Tujuan

### 1.1 Executive Summary
**SkillPath** adalah aplikasi web berbasis *State-Space Graph Search* yang merancang urutan pembelajaran dan transisi karir paling efisien bagi mahasiswa atau pencari kerja. Pengguna memasukkan keahlian yang sudah dikuasai, memilih target profesi, serta menetapkan batasan pencarian (maksimal jam belajar per minggu, preferensi modul gratis, dan mode optimasi). Sistem memodelkan katalog kursus dan prasyarat kompetensi sebagai *Directed Acyclic Graph* (DAG) berbobot, lalu menjalankan **A\* Search** dan **Beam Search** untuk menemukan jalur belajar optimal beserta alternatif rutenya. Setiap keputusan pencarian ditampilkan secara transparan melalui visualisasi graf, rincian biaya langkah $g(n)$, nilai heuristik sisa kesenjangan keahlian $h(n)$, serta perbandingan langsung terhadap algoritma pencarian dasar (BFS dan Dijkstra).

### 1.2 Latar Belakang Masalah
Mahasiswa tingkat akhir dan pencari kerja di bidang teknologi sering menghadapi dua masalah utama saat merencanakan peningkatan kompetensi:
1. **Fragmentasi prasyarat belajar:** Katalog kursus daring tersedia dalam jumlah besar, tetapi urutan pengambilan materi sering tidak terstruktur. Mengambil topik lanjutan sebelum menguasai prasyarat dasar menyebabkan kegagalan pemahaman dan pemborosan waktu.
2. **Rekomendasi statis yang mengabaikan konteks individu:** Peta jalan belajar (*roadmap*) konvensional berbentuk daftar statis yang sama untuk semua orang. Peta jalan tersebut tidak menyesuaikan diri dengan keahlian yang sudah dimiliki pengguna, batas waktu mingguan, maupun batasan biaya kursus.

Masalah ini merupakan persoalan **pencarian jalur optimal pada ruang keadaan (*State-Space Pathfinding*)** dengan prasyarat (*preconditions*) dan batasan sumber daya (*constraints*), bukan sekadar penyaringan kata kunci atau klasifikasi statis.

### 1.3 Maksud & Tujuan
- **Maksud:** Membangun sistem pendukung keputusan berbasis metode *Searching* yang dapat diaudit langkah demi langkah untuk menyusun jalur pembelajaran terstruktur menuju target profesi nyata.
- **Tujuan Teknis:**
  1. Memodelkan taksonomi keahlian dan katalog kursus nyata dari Kaggle ke dalam graf berarah berbobot yang bebas siklus prasyarat (*DAG*).
  2. Mengimplementasikan algoritma **A\* Search** dengan fungsi heuristik *admissible* dan **Beam Search** untuk menghasilkan hingga tiga rute alternatif (*Jalur Tercepat*, *Jalur Termurah*, dan *Jalur Kesiapan Tertinggi*).
  3. Menyediakan tolok ukur empiris (*benchmark*) antara **BFS**, **Dijkstra**, **A\***, dan **Beam Search** berdasarkan jumlah node diekspansi, waktu eksekusi, dan total biaya jalur.
  4. Mengemas seluruh fitur ke dalam aplikasi web Streamlit yang mematuhi standar *anti-slop* (desain terarah melalui `DESIGN.md`, kontras terukur, tangguh pada *edge case*, dan teks UI terpisah dari logika AI).

---

## 2. Spesifikasi Metode AI & Arsitektur Sistem

### 2.1 Arsitektur End-to-End Pipeline
Sistem dibagi menjadi dua fase eksekusi agar aplikasi web tetap ringan dan responsif saat demo:

1. **Offline Knowledge Base Pipeline (Notebook & Data Prep):**
   - Input data mentah dari Kaggle (katalog kursus dan profil keahlian lowongan kerja).
   - Pembersihan data, normalisasi nama keahlian ke taksonomi kanonik, serta ekstraksi bobot relevansi menggunakan `TfidfVectorizer` dan *cosine similarity* dari `scikit-learn`.
   - Konstruksi graf prasyarat dan modul belajar tervalidasi menjadi berkas terstruktur (`data/processed/skills_taxonomy.json`, `data/processed/courses_catalog.json`, `data/processed/role_targets.json`).
2. **Online Search Engine & Web App (`core/` + `app.py`):**
   - Pengguna memasukkan keahlian awal $s_0$, target peran $T$, dan batasan (*constraints*).
   - `core/graph_builder.py` memfilter modul yang memenuhi batasan pengguna (misalnya hanya modul gratis atau durasi di bawah batas).
   - `core/search_engine.py` menjalankan A* Search, Beam Search, serta pembanding BFS dan Dijkstra secara langsung di memori.
   - `app.py` merender jalur terpilih, visualisasi graf langkah demi langkah, panel inspeksi $f(n) = g(n) + h(n)$, dan metrik performa pencarian.

### 2.2 Formulasi Matematis Metode Searching

#### A. Definisi Ruang Keadaan (*State Space*)
- Himpunan seluruh keahlian kanonik: $\mathcal{K} = \{k_1, k_2, \dots, k_n\}$.
- **Keadaan (*State*):** $s \subseteq \mathcal{K}$, merepresentasikan himpunan keahlian yang telah dikuasai pada suatu titik pencarian.
- **Keadaan Awal (*Initial State*):** $s_0 \subseteq \mathcal{K}$, himpunan keahlian yang dicentang pengguna.
- **Uji Tujuan (*Goal Test*):** Diberikan himpunan keahlian target profesi $T \subseteq \mathcal{K}$, suatu keadaan $s$ memenuhi tujuan apabila $T \subseteq s$ (seluruh kompetensi inti target telah tercakup), atau dalam mode toleransi parsial memenuhi cakupan berbobot $\frac{\sum_{k \in T \cap s} w_k}{\sum_{k \in T} w_k} \ge \tau$.
- **Aksi & Model Transisi:** Setiap modul belajar $m \in \mathcal{M}$ didefinisikan oleh tupel $(\text{Pre}(m), \text{Add}(m), \text{hours}(m), \text{price}(m), \text{rel}(m, T))$:
  - Modul $m$ hanya dapat diambil pada keadaan $s$ jika prasyaratnya terpenuhi: $\text{Pre}(m) \subseteq s$.
  - Untuk mencegah langkah sia-sia dan siklus pada graf keadaan, modul $m$ hanya diekspansi bila memberikan minimal satu keahlian baru yang relevan atau membuka prasyarat menuju $T$: $\text{Add}(m) \setminus s \neq \emptyset$.
  - Keadaan berikutnya: $s' = s \cup \text{Add}(m)$.

#### B. Fungsi Biaya Langkah $c(m)$ per Mode Optimasi
Agar pencarian tidak terjebak pada siklus biaya nol, setiap langkah memiliki biaya positif tegas $c(m) > 0$:
1. **Mode Jalur Tercepat (*Time-Optimal*):**
   $$c_{\text{time}}(m) = \text{hours}(m)$$
2. **Mode Jalur Termurah (*Cost-Optimal*):**
   $$c_{\text{cost}}(m) = \text{price}(m) + \epsilon \cdot \text{hours}(m)$$
   dengan $\epsilon = 0.01$ sebagai pemecah seri positif agar di antara dua modul gratis, sistem memilih modul dengan durasi lebih singkat.
3. **Mode Kesiapan Tertinggi (*Relevance-Weighted*):**
   $$c_{\text{rel}}(m) = \frac{\text{hours}(m)}{1 + \alpha \cdot \text{rel}(m, T)}$$
   dengan $\alpha > 0$ sehingga modul yang paling sesuai dengan deskripsi kerja target memiliki biaya efektif lebih rendah.

#### C. Fungsi Heuristik $h(s)$ dan Pembuktian Admissibility
Untuk setiap keahlian target yang belum dikuasai $R(s) = T \setminus s$:
- Definisikan biaya minimum teoretis per keahlian $k \in R(s)$ sebagai:
  $$c_{\min}(k) = \min_{m \in \mathcal{M},\; k \in \text{Add}(m)} c(m)$$
- Jika satu modul dapat mengajarkan maksimal lebih dari satu keahlian target sekaligus, penjumlahan langsung $\sum c_{\min}(k)$ berpotensi melebihi biaya sebenarnya (*overestimate*). Oleh karena itu, digunakan fungsi heuristik **Max-Cost Skill Gap** yang terbukti *admissible*:
  $$h_{\text{adm}}(s) = \begin{cases} 0, & \text{jika } R(s) = \emptyset \\ \max_{k \in R(s)} c_{\min}(k), & \text{jika } R(s) \neq \emptyset \end{cases}$$
- **Bukti Admissibility:** Untuk mencapai tujuan dari keadaan $s$, setiap keahlian $k \in R(s)$ wajib diperoleh melalui minimal satu modul yang mengajarkannya. Secara khusus, keahlian tersisa dengan biaya minimum terbesar membutuhkan sekurang-kurangnya biaya $\max_{k \in R(s)} c_{\min}(k)$. Karena semua biaya langkah bernilai positif, tidak mungkin ada lintasan sah menuju tujuan dengan biaya total lebih kecil dari $h_{\text{adm}}(s)$. Dengan demikian $0 \le h_{\text{adm}}(s) \le h^*(s)$ selalu terpenuhi, menjamin **A\* Search** menemukan solusi optimal.
- Selain $h_{\text{adm}}(s)$, aplikasi juga menyediakan opsi eksperimental **Weighted / Fractional Set-Cover Heuristic** pada panel inspeksi untuk mendemonstrasikan pertukaran (*trade-off*) antara kecepatan ekspansi node dan jaminan optimalitas saat ditanya dosen penguji.

#### D. Beam Search untuk Alternatif Rute
Pada graf dengan banyak modul paralel, pengguna sering membutuhkan lebih dari satu opsi rencana belajar. **Beam Search** dengan lebar berkas $\beta$ (dapat diatur di UI, bawaan $\beta = 5$) memperluas maksimum $\beta$ keadaan terbaik pada setiap tingkat kedalaman berdasarkan skor $f(s) = g(s) + h(s)$. Pendekatan ini membatasi penggunaan memori tetap $O(\beta)$ dan menghasilkan kandidat rute alternatif yang dapat dibandingkan langsung dengan jalur optimal A*.

### 2.3 Strategi Pemilihan Dataset & Knowledge Base
- Dataset utama dikurasi dari **Kaggle** (katalog kursus daring seperti *Coursera Course Dataset* atau *Udemy Courses* yang memuat judul, deskripsi, tingkat kesulitan, durasi/jam, rating, dan harga; dipadukan dengan dataset *Data Science / Tech Job Postings & Skills* untuk memetakan kompetensi tiap profesi target).
- Ukuran basis pengetahuan disaring ke skala yang padat dan terkurasi (sekitar 40 hingga 80 keahlian kanonik dan 120 hingga 250 modul belajar yang saling terhubung dengan prasyarat jelas) agar pencarian interaktif di Streamlit Cloud selesai dalam hitungan milidetik hingga di bawah 2 detik tanpa kehabisan memori.
- Validasi integritas graf wajib dijalankan di notebook: memastikan tidak ada *dead-end* untuk seluruh target profesi bawaan ketika tanpa filter ekstrem, serta memastikan graf prasyarat bebas siklus (*acyclic*).

### 2.4 Metrik Evaluasi Performa Sistem
Seluruh metrik berikut dihitung otomatis oleh kode pengujian di notebook dan ditampilkan di tab analitik aplikasi (tidak ada angka statis atau klaim tanpa eksekusi):
1. **Nodes Expanded:** Jumlah total keadaan yang dievaluasi keluar dari *frontier* sebelum tujuan tercapai.
2. **Search Pruning Ratio:** Persentase pengurangan node yang diekspansi oleh A* dibandingkan BFS atau Dijkstra pada skenario yang sama.
3. **Execution Time (ms):** Waktu komputasi pencarian diukur dengan `time.perf_counter()`.
4. **Path Cost & Duration:** Total jam belajar dan total biaya jalur hasil pencarian.
5. **Goal Reachability & Optimality Gap:** Verifikasi apakah jalur hasil Beam Search menyamai biaya optimal A* ($g_{\text{beam}} / g_{\text{A*}}$).

---

## 3. Pemetaan Referensi Wajib Dosen

| Tautan Referensi | Peran Konkret dalam Proyek SkillPath | Bukti Implementasi di Artefak |
| :--- | :--- | :--- |
| `https://www.kaggle.com/` | Sumber data empiris katalog kursus dan kebutuhan keahlian lowongan kerja industri. | Berkas sumber mentah & skrip pembersihan di `notebooks/01_data_curation_and_graph.ipynb` serta `data/processed/`. |
| `https://scikit-learn.org/stable/` | Ekstraksi fitur teks deskripsi kursus & lowongan kerja (`TfidfVectorizer`), penghitungan kemiripan kosinus (`cosine_similarity`) untuk membobot relevansi modul terhadap profesi, serta perhitungan metrik evaluasi. | Modul `notebooks/01_data_curation_and_graph.ipynb` dan pembobot relevansi pada `data/processed/courses_catalog.json`. |
| `https://www.asimovinstitute.org/neural-network-zoo` | Landasan komparatif pada Tinjauan Pustaka (Laporan & Slide) yang menjelaskan mengapa arsitektur *Graph Search* (A*/Beam Search) dipilih alih-alih model neural dari taksonomi *Neural Network Zoo* (seperti MLP atau RNN) yang sulit menjamin kepatuhan *hard preconditions* dan transparansi jalur, serta memetakan potensi integrasi *MLP Heuristic Estimator* pada pengembangan lanjutan. | Bab Tinjauan Pustaka & Metodologi di Laporan Akhir serta 1 slide khusus di Dek Presentasi. |
| `https://medium.com/` | Referensi teknik implementasi struktur graf DAG dengan `networkx`, pola algoritma A* dan Beam Search di Python, serta optimasi *session state* Streamlit. | Daftar sitasi metodologi di Laporan Akhir dan pola kode di `core/search_engine.py`. |
| `https://streamlit.io/` | Kerangka kerja utama web app interaktif (`st.tabs`, `st.sidebar`, visualisasi graf dengan `graphviz`/Plotly, dan hosting Streamlit Community Cloud). | `app.py`, `DESIGN.md`, dan tautan deployment aktif. |

---

## 4. Spesifikasi Fitur & Desain Web App (Anti-Slop UI/UX)

### 4.1 Spesifikasi Fitur Inti & Analitik
1. **Panel Konfigurasi Pencarian (Sidebar / Input Terstruktur):**
   - Pemilihan **Target Profesi** (misal: *Data Analyst*, *Machine Learning Engineer*, *Backend Python Developer*, *BI Specialist*, *Data Engineer*).
   - Pemilihan **Keahlian Awal** (*multiselect* atau *preset* profil mahasiswa seperti "Pemula Python", "Lulusan Dasar Statistika", atau "Sudah Kuasai SQL").
   - Pemilihan **Mode Optimasi** (*Jalur Tercepat*, *Jalur Termurah*, *Kesiapan Tertinggi*).
   - Pengaturan **Batasan Pencarian (*Constraints*):** Maksimal jam belajar per minggu, maksimal anggaran atau filter kursus gratis saja, dan lebar berkas *Beam Width* ($\beta$).
2. **Tampilan Jalur Rekomendasi & 3 Rute Alternatif:**
   - Daftar langkah terurut (Langkah 1, Langkah 2, dst.) lengkap dengan prasyarat yang terpenuhi, keahlian baru yang didapat, durasi, biaya, dan tombol inspeksi alasan pemilihan modul.
   - Tab perbandingan 3 rute alternatif (*Tercepat*, *Termurah*, *Kesiapan Tertinggi*) beserta estimasi jumlah minggu penyelesaian berdasarkan batas jam/minggu pengguna.
3. **Visualisasi Graf Pencarian & Explainability Inspector:**
   - Diagram DAG interaktif yang membedakan secara visual: keahlian awal, jalur terpilih, modul alternatif yang dievaluasi *Beam Search*, dan cabang yang dipangkas.
   - Tabel jejak iterasi A* yang menampilkan nilai nyata $g(n)$, $h(n)$, dan $f(n) = g(n) + h(n)$ pada langkah pencarian sehingga dosen dapat mengaudit cara kerja algoritma secara langsung.
4. **Benchmark Performa Pencarian (A* vs Beam vs Dijkstra vs BFS):**
   - Grafik batang dan tabel perbandingan *Nodes Expanded*, *Execution Time (ms)*, dan *Total Path Cost* yang dihitung langsung saat pengguna menekan tombol jalankan pencarian.

### 4.2 Penanganan Edge Cases
Sistem wajib menangani kondisi tepi tanpa mengalami *crash* atau menampilkan layar kosong membingungkan:
- **Target sudah terpenuhi sejak awal ($T \subseteq s_0$):** Menampilkan status informatif bahwa seluruh kompetensi inti target sudah dikuasai, beserta saran modul pengayaan opsional.
- **Tidak ada jalur yang memenuhi batasan (*No Feasible Path*):** Misalnya pengguna mengaktifkan filter "Gratis Saja" sementara suatu keahlian prasyarat hanya tersedia pada modul berbayar. Sistem menampilkan *error/empty state* yang menjelaskan secara spesifik *skill* mana yang menjadi penghambat (*bottleneck skill*) dan menyarankan pelonggaran batasan yang relevan.
- **Input kosong / tidak memilih target atau batas jam = 0:** Validasi langsung sebelum menjalankan mesin pencarian dengan pesan koreksi yang jelas.
- **Graf berkapasitas besar pada BFS:** Batas pengaman (*safety cap* jumlah iterasi maksimal pada pembanding BFS agar server Streamlit Cloud tidak mengalami *timeout*) disertai label eksplisit apabila BFS dihentikan pada batas aman.

### 4.3 Standar Anti-Slop UI/UX & Pemisahan Teks UI
- **Pembuatan `DESIGN.md` Wajib:** Sebelum menyusun `app.py` pada fase implementasi, file `DESIGN.md` akan dibuat di root proyek untuk mengunci arah visual: dial `ENERGY 1 / RHYTHM 2 / MOTION 1` (gaya *technical editorial* yang rapi untuk aplikasi analitik akademik), palet maksimal 3 warna inti (basis terang bersih + teks gelap berkontras tinggi >= 4.5:1) dan 1 warna aksen tegas untuk jalur aktif/CTA utama, serta tanpa gradien biru-ungu dekoratif, tanpa *glassmorphism* berlebih, tanpa kartu bersarang (*nested boxes*), dan tanpa emoji dekoratif di judul atau tombol.
- **Status UI Lengkap (R-27):** Tersedia tampilan *Empty State* (panduan awal sebelum pencarian dijalankan), *Loading State* (indikator proses saat kalkulasi graf berjalan), dan *Error State* (ketika batasan tidak memungkinkan jalur ditemukan).
- **Zero Placebo Controls (R-26):** Setiap tombol, filter, dan fitur ekspor (misal unduh rencana belajar ke CSV/Markdown) wajib berfungsi nyata.
- **Pemisahan Teks UI untuk Rekan Kelompok:** Seluruh label tombol, judul tab, teks bantuan, dan pesan kesalahan disimpan dalam satu file konfigurasi khusus `core/ui_copy.py` (dictionary/konstanta terstruktur). Rekan kelompok dapat memperbaiki tata bahasa atau istilah UI di file tersebut tanpa perlu menyentuh kode algoritma di `core/search_engine.py`.

---

## 5. Tech Stack, Struktur Folder Proyek & Rencana Deployment

### 5.1 Tech Stack & `requirements.txt`
- **Bahasa:** Python 3.10+
- **Web & Visualisasi:** `streamlit`, `plotly`, `graphviz` (atau `streamlit-agraph` / `altair` sesuai kompatibilitas Streamlit Cloud)
- **Algoritma Graf & Data:** `networkx`, `pandas`, `numpy`
- **Pembobotan Fitur & Evaluasi:** `scikit-learn`
- **Pengujian:** `pytest` (untuk *unit test* mesin pencarian A*, Beam Search, uji *admissibility*, dan *edge cases*)

### 5.2 Struktur Folder Proyek
```text
projek_sistemcerdas/
├── AGENTS.md                         # Aturan anti-slop & quality mandate
├── DESIGN.md                         # Spesifikasi arah visual UI (dibuat sebelum app.py)
├── PRD.md                            # Dokumen acuan utama proyek ini
├── README.md                         # Panduan instalasi & eksekusi lokal untuk rekan/penguji
├── requirements.txt                  # Daftar dependensi Python terkunci
├── app.py                            # Lapisan antarmuka Streamlit (memanggil core/ & ui_copy)
├── data/
│   ├── raw/                          # Sampel/skrip unduh dataset Kaggle
│   └── processed/                    # Graf terkurasi (skills, courses, role_targets JSON)
├── notebooks/
│   ├── 01_data_curation_and_graph.ipynb   # Pembersihan data Kaggle, TF-IDF, konstruksi DAG
│   └── 02_search_benchmark_eval.ipynb     # Uji empiris BFS vs Dijkstra vs A* vs Beam Search
├── core/
│   ├── __init__.py
│   ├── models.py                     # Struktur data Skill, Course, SearchNode, SearchResult
│   ├── graph_builder.py              # Pembaca data, filter constraint, validasi DAG
│   ├── heuristics.py                 # Implementasi h_adm(s) dan pembanding heuristik
│   ├── search_engine.py              # A*, Beam Search, Dijkstra, dan BFS beserta trace log
│   └── ui_copy.py                    # Seluruh teks/label UI terpisah agar mudah direvisi rekan
├── tests/
│   └── test_search_engine.py         # Pengujian unit kebenaran rute, admissibility, dan edge cases
└── docs/
    ├── LAPORAN_AKHIR.md              # Paket 3: Naskah lengkap laporan akademik
    ├── SLIDE_BLUEPRINT.md            # Paket 4: Blueprint 14 slide + speaker notes
    └── PANDUAN_DEMO_PRESENTASI.md    # Paket 5: Runbook demo, skrip video, skrip 2 pembicara, 10 Q&A
```

### 5.3 Rencana Deployment (Streamlit Community Cloud)
1. Pastikan seluruh kode, `requirements.txt`, `packages.txt` (jika memakai binary `graphviz` sistem), dan `data/processed/` sudah di-commit ke repositori GitHub publik/akses tim.
2. Hubungkan akun GitHub ke `share.streamlit.io`, pilih branch `main` dan file utama `app.py`.
3. Verifikasi aplikasi berjalan tanpa error di URL publik, jalankan seluruh skenario *click-through* (Desktop dan Mobile viewport), lalu catat URL live tersebut ke `README.md`, Laporan Akhir, dan Slide Presentasi.

---

## 6. Roadmap Pengerjaan Menuju Sesi 15 & Checklist Review Rekan

### 6.1 Milestone Pengerjaan Terpusat
- **Milestone 1 (Data & Engine AI):** Kurasi data Kaggle via notebook, pembobotan TF-IDF `scikit-learn`, implementasi `core/` (A*, Beam Search, Dijkstra, BFS) dan `tests/test_search_engine.py`, serta menjalankan `02_search_benchmark_eval.ipynb` untuk menghasilkan angka evaluasi nyata.
- **Milestone 2 (Desain & Web App):** Penyusunan `DESIGN.md`, pembangunan `app.py` + `core/ui_copy.py`, verifikasi *Delivery Gate* `anti-slop` (kontras, mobile, *edge case*, tanpa tombol palsu), serta deployment ke Streamlit Community Cloud.
- **Milestone 3 (Deliverables Akademik & Kesiapan Presentasi):** Penulisan Paket 3 (`LAPORAN_AKHIR.md`), Paket 4 (`SLIDE_BLUEPRINT.md`), dan Paket 5 (`PANDUAN_DEMO_PRESENTASI.md`), diikuti sesi QA dan gladi bersih bersama Rekan Kelompok.

### 6.2 Checklist Review Sederhana untuk Rekan Kelompok
Rekan kelompok tidak perlu menulis ulang kode inti. Tugas QA dan review rekan dirangkum dalam daftar cek berikut:
- [ ] **Uji Instalasi Lokal:** Mengikuti langkah di `README.md` dari awal di laptop sendiri hingga `streamlit run app.py` berjalan tanpa galat.
- [ ] **Uji 5 Skenario Demo:** Mencoba 3 skenario normal (target profesi berbeda) dan 2 skenario *edge case* (filter mustahil + skill target sudah terpenuhi), lalu mencatat jika ada tampilan terpotong di layar laptop maupun HP.
- [ ] **Review Bahasa UI:** Membaca teks pada `core/ui_copy.py` dan antarmuka web untuk memastikan istilah bahasa Indonesia/Inggris konsisten dan mudah dipahami dosen.
- [ ] **Proofreading Laporan & Slide:** Mengecek tata tulis, penomoran bab/tabel/gambar, kesesuaian angka di laporan dengan hasil notebook, serta memastikan tidak ada slide yang penuh teks.
- [ ] **Latihan Pembagian Bicara:** Menguasai ringkasan sistem di Paket 5 dan berlatih transisi presentasi serta tanya jawab sebelum Sesi ke-15.

---

## 7. Blueprint Deliverables Akhir (5 Paket Output Mendalam)

### Paket 1: Aplikasi Web Interaktif + Deployment
- Source code lengkap dan modular (`app.py`, `core/`, `DESIGN.md`, `tests/`).
- Live URL aktif di Streamlit Community Cloud + instruksi eksekusi lokal teruji.
- Fitur ekspor hasil rencana belajar (Markdown/CSV) yang berfungsi penuh.

### Paket 2: Artefak AI & Dokumentasi Teknis
- Dataset terkurasi di `data/processed/` beserta dokumentasi sumber Kaggle aslinya di `data/raw/SOURCES.md`.
- Dua notebook Jupyter (`01_data_curation_and_graph.ipynb` dan `02_search_benchmark_eval.ipynb`) yang menghasilkan tabel dan grafik metrik empiris untuk disitasi di laporan.
- `requirements.txt` dan `README.md` terstruktur untuk reproduksibilitas penuh oleh rekan dan dosen penguji.

### Paket 3: File Laporan Akhir Lengkap (`docs/LAPORAN_AKHIR.md`)
Format akademik mendalam siap konversi ke DOCX/LaTeX dengan struktur:
1. **Abstrak** (ringkasan masalah, metode A* & Beam Search, serta hasil pengukuran nyata dari pengujian).
2. **Bab I Pendahuluan** (latar belakang, rumusan masalah, batasan, tujuan, manfaat).
3. **Bab II Tinjauan Pustaka** (konsep *Knowledge-Based Systems*, *State-Space Search*, A*, Beam Search, TF-IDF untuk pemetaan kompetensi, posisi komparatif terhadap arsitektur *Neural Network Zoo*, serta sitasi 5 referensi wajib dosen).
4. **Bab III Metodologi & Arsitektur Sistem** (desain DAG, formulasi matematis $g(n)$ dan $h_{\text{adm}}(n)$, bukti *admissibility*, arsitektur modul `core/`, alur UI).
5. **Bab IV Implementasi & Pengujian** (cuplikan arsitektur kode inti, hasil eksperimen notebook perbandingan BFS vs Dijkstra vs A* vs Beam Search, pengujian *unit test* dan skenario *edge case*).
6. **Bab V Kesimpulan & Pengembangan ke Depan** (ringkasan temuan terukur, keterbatasan saat ini, dan *roadmap* integrasi API lowongan kerja serta estimator heuristik neural).

### Paket 4: File Materi Presentasi (`docs/SLIDE_BLUEPRINT.md`)
Blueprint dek **14 slide** bebas tembok teks (maksimal 1 pesan utama per slide, visual/diagram dominan, dilengkapi *speaker notes*):
- Slide 1: Judul Proyek, Identitas Kelompok (2 Orang), & Subjudul Masalah.
- Slide 2: Masalah Nyata (Mengapa Peta Jalan Belajar Statis Gagal).
- Slide 3: Mengapa Metode *Searching* (A* & Beam Search) Tepat untuk Kasus Ini.
- Slide 4: Sumber Data & Pemrosesan Knowledge Base (Kaggle + TF-IDF `scikit-learn`).
- Slide 5: Pemodelan Graf Kompetensi (DAG, Prasyarat, dan State Space).
- Slide 6: Cara Kerja Matematis A* ($f(n) = g(n) + h(n)$) & Jaminan *Admissibility*.
- Slide 7: Peran Beam Search dalam Menyediakan 3 Rute Alternatif.
- Slide 8: Posisi Arsitektur Sistem terhadap Referensi *Neural Network Zoo* (Kapan Memilih Graph Search vs Neural Net).
- Slide 9: Arsitektur Aplikasi Web Modular (`core/` vs `app.py`).
- Slide 10: Hasil Benchmark Empiris (Grafik Nyata BFS vs Dijkstra vs A* vs Beam Search dari Notebook).
- Slide 11: Penanganan *Edge Cases* & Keandalan Sistem.
- Slide 12: Tangkapan Layar & Alur Live Demo Aplikasi Web.
- Slide 13: *Future Roadmap* & Skalabilitas Pasca-Kuliah.
- Slide 14: Kesimpulan & Penutup (Siap Tanya Jawab).

### Paket 5: Panduan Demo & Presentasi Sesi 15 (`docs/PANDUAN_DEMO_PRESENTASI.md`)
1. **Live Demo Runbook (Target Durasi Demo: 3 hingga 4 Menit):**
   - **Langkah 1 (Happy Path - 1.5 menit):** Pilih target *Machine Learning Engineer*, centang skill awal `Python Basics` dan `SQL`, mode *Jalur Tercepat*, batas 10 jam/minggu. Tunjukkan graf DAG, urutan langkah belajar, dan inspeksi nilai $g(n)$, $h(n)$, $f(n)$.
   - **Langkah 2 (Constraint Switch - 1 menit):** Ubah mode ke *Jalur Termurah* dan aktifkan filter *Gratis Saja* untuk menunjukkan bagaimana rute berubah secara dinamis.
   - **Langkah 3 (Benchmark & Edge Case - 1 menit):** Buka tab Benchmark (tunjukkan selisih node yang diekspansi A* dibanding BFS/Dijkstra), lalu uji *edge case* (misal pilih target dengan prasyarat berbayar sambil mengunci filter gratis agar pesan *bottleneck skill* muncul rapi).
   - **Skenario Video Rekaman Cadangan (2 hingga 3 Menit):** Naskah rekaman layar berurutan (1080p, tanpa musik latar, narasi jelas) mencakup 3 skenario di atas sebagai cadangan mutlak bila koneksi internet ruang sidang bermasalah.
2. **Panduan Presentasi Berimbang 2 Orang (Total 10 hingga 12 Menit termasuk Demo):**
   - **Pembicara 2 (Rekan Kelompok):** Membuka presentasi (Slide 1 hingga 5: masalah nyata, sumber data Kaggle & TF-IDF, pemodelan graf DAG) dan menutup dengan Slide 13 hingga 14 (*Future Roadmap* & Kesimpulan) + membantu mengoperasikan input saat *Live Demo*.
   - **Pembicara 1 (Lead Builder):** Menjelaskan inti algoritma & arsitektur (Slide 6 hingga 11: A*, bukti *admissibility*, Beam Search, komparasi Neural Network Zoo, hasil benchmark) serta memandu narasi teknis selama Demo (Slide 12).
   - **Skrip Transisi Bicara:** Kalimat penghubung alami saat estafet antar-pembicara agar presentasi terasa menyatu.
3. **Ringkasan Cepat Pemahaman Sistem untuk Rekan Kelompok:**
   - Penjelasan non-teknis berisiko rendah dalam 1 halaman agar rekan memahami alur kerja sistem secara utuh tanpa harus menghafal kode.
4. **Bank 10 Pertanyaan Kritis Dosen Penguji + Jawaban Teknis Kuat:**
   - Mencakup pertanyaan seputar: (1) Mengapa tidak memakai ML/LLM saja; (2) Bukti bahwa heuristik $h(n)$ *admissible*; (3) Apa perbedaan nyata A* dan Beam Search di proyek ini; (4) Bagaimana mencegah siklus/loop prasyarat di graf; (5) Bagaimana jika ada dua kursus dengan biaya dan efek sama; (6) Mengapa pakai TF-IDF dari `scikit-learn` pada metode Searching; (7) Apa peran tautan *Neural Network Zoo* jika aplikasi tidak memakai neural network; (8) Bagaimana sistem menangani *cold start* atau skill baru; (9) Mengapa BFS dibatasi/lebih lambat pada skenario tertentu; (10) Bagaimana validasi bahwa jalur yang dihasilkan benar-benar masuk akal secara kurikulum.
