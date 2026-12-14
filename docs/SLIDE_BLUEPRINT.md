# Blueprint Materi Presentasi Sesi 15: SkillPath (14 Slide)

**Prinsip Desain Slide (Anti-Slop):** Maksimal 1 pesan utama per slide, maksimal 3 hingga 4 poin ringkas per slide (bebas dinding teks), ukuran huruf badan minimal 18pt, gunakan palet `DESIGN.md` (`#F7F5F0` latar, `#182026` teks, `#164E63` warna utama, `#B45309` aksen), dan utamakan diagram atau grafik nyata daripada paragraf panjang.

---

## Slide 1: Judul & Identitas Proyek
- **Judul Slide:** SkillPath: Pencari Jalur Belajar & Transisi Karir Adaptif
- **Subjudul:** Aplikasi Web Berbasis *State-Space Graph Search* (A\* & Beam Search) | Proyek Akhir Sistem Cerdas
- **Visual / Layout:** Latar bersih `#F7F5F0`, blok aksen kiri `#164E63`, nama kedua anggota kelompok, nama dosen pengampu, dan badge metode wajib: **Knowledge Base Method: Searching**.
- **Speaker Notes (Pembicara 2 - Rekan):** "Selamat pagi/siang Bapak/Ibu dosen dan rekan-rekan. Kami mempresentasikan SkillPath, sistem perencana jalur belajar berbasis metode Searching yang membantu mahasiswa menyusun urutan kursus menuju target profesi secara terukur."

## Slide 2: Masalah Nyata di Balik Proyek
- **Pesan Utama:** Peta jalan belajar statis gagal menjawab kebutuhan pembelajar dengan latar belakang dan batasan yang berbeda.
- **Poin Visual (3 kartu horizontal sejajar tanpa teks panjang):**
  1. Prasyarat terlewat: mengambil materi lanjutan tanpa fondasi menurunkan efektivitas belajar.
  2. Konteks awal diabaikan: mahasiswa yang sudah bisa Python dan SQL dipaksa mengikuti urutan pemula yang sama.
  3. Batasan sumber daya: waktu belajar mingguan dan anggaran tiap orang berbeda.
- **Speaker Notes (Pembicara 2 - Rekan):** "Masalahnya bukan kekurangan kursus, melainkan kebingungan memilih urutan yang sah sesuai prasyarat, skill awal, dan waktu yang kita miliki."

## Slide 3: Mengapa Metode Searching Tepat untuk Kasus Ini
- **Pesan Utama:** Penyusunan jalur belajar adalah persoalan *State-Space Pathfinding* dengan prasyarat keras, bukan klasifikasi statis.
- **Visual / Layout:** Diagram alur 3 langkah sederhana: `Profil Awal s_0` -> `Penelusuran Aksi Kursus (Precondition Checked)` -> `Target Profesi T`.
- **Poin Kunci:**
  - Setiap modul memiliki prasyarat tegas ($\text{Pre}(m) \subseteq s$) dan dampak keahlian ($\text{Add}(m)$).
  - Hasil pencarian transparan dan dapat diaudit langkah demi langkah.
- **Speaker Notes (Pembicara 2 - Rekan):** "Karena urutan prasyarat tidak boleh dilanggar, pendekatan Searching memungkinkan sistem mengevaluasi kombinasi modul secara logis dan membuktikan mengapa satu urutan lebih hemat waktu atau biaya."

## Slide 4: Sumber Data Nyata & Pembobotan Kompetensi (Kaggle + Scikit-learn)
- **Pesan Utama:** Basis pengetahuan dibangun dari data empiris katalog kursus dan lowongan kerja nyata, bukan data karangan.
- **Visual / Layout:** Grafik asli `docs/assets/dataset_difficulty_dist.png` di sebelah kanan; ringkasan angka di kiri:
  - `coursera_courses.csv` (Kaggle): **3.522** kursus mentah -> **3.105** layak -> **171** modul terkurasi (**74** multi-skill).
  - `data_science_jobs.csv` (Kaggle): **270** lowongan kerja (*Data Analyst*, *Data Science*, *Cyber Security*).
  - **Scikit-learn:** `TfidfVectorizer` + `cosine_similarity` memetakan relevansi kursus ke **5** target profesi.
- **Speaker Notes (Pembicara 2 - Rekan):** "Kami memakai dua dataset Kaggle yang dibersihkan lalu dibobotkan secara objektif memakai TF-IDF Scikit-learn, sehingga nilai relevansi tiap modul terhadap profesi berasal dari deskripsi lowongan nyata."

## Slide 5: Pemodelan Graf Kompetensi (DAG & Bitmask State Space)
- **Pesan Utama:** 31 keahlian kanonik dan 38 relasi prasyarat membentuk *Directed Acyclic Graph* (DAG) bebas siklus.
- **Visual / Layout:** Tangkapan layar potongan DAG dari Tab 2 aplikasi (atau diagram pohon sederhana `Python Basics` -> `Data Wrangling` -> `Supervised ML` -> `Neural Networks` -> `NLP`).
- **Poin Kunci:**
  - Tervalidasi bebas siklus oleh `networkx.is_directed_acyclic_graph`.
  - Setiap status keahlian dikodekan sebagai integer *bitmask* 31-bit agar transisi berjalan dalam $O(1)$.
- **Speaker Notes (Pembicara 2 - Rekan):** "Sebelum mencari jalur, kami memodelkan 31 keahlian ke dalam DAG. Berikutnya, rekan saya akan menjelaskan cara kerja matematis algoritma A* dan Beam Search di atas graf ini."

## Slide 6: Cara Kerja Matematis A* Search & Bukti Admissibility
- **Pesan Utama:** A* mengevaluasi $f(s) = g(s) + h(s)$ menggunakan heuristik *admissible* agar jalur tetap optimal sekaligus hemat ekspansi.
- **Visual / Layout:** Rumus besar terpusat + tabel kecil 3 mode biaya langkah:
  - $g(s)$: biaya kumulatif (*Tercepat*: jam; *Termurah*: indeks biaya + tie-breaker; *Kesiapan*: jam / relevansi TF-IDF).
  - $h_{\text{adm}}(s) = \max\left(\max_{k \in R(s)} c_{\min}(k),\; \sum_{k \in R(s)} \min_{m: k \in \text{Add}(m)} \frac{c(m)}{|\text{Add}(m) \cap R(s)|}\right)$.
  - Terbukti secara matematis $0 \le h_{\text{adm}}(s) \le h^*(s)$ di seluruh keadaan.
- **Speaker Notes (Pembicara 1 - Lead):** "Kunci A* ada pada fungsi heuristik h(s) yang menggabungkan Max-Cost dan Fractional Set-Cover. Karena kedua suku tidak pernah melebihi biaya sisa sebenarnya, A* dijamin menemukan rute seoptimal Dijkstra."

## Slide 7: Peran Beam Search & 3 Strategi Rute Alternatif
- **Pesan Utama:** Beam Search ($\beta$) menyediakan alternatif rute cepat dengan memori terbatas $O(\beta)$ untuk dibandingkan dengan jalur optimal A*.
- **Visual / Layout:** Tabel nyata dari `docs/assets/mode_comparison.csv` untuk *Data Analyst* & *ML Engineer*:
  - *Tercepat* vs *Termurah* (indeks biaya 0 / seluruhnya audit gratis) vs *Kesiapan Tertinggi* (skor relevansi tertinggi).
  - Perbandingan A* vs Beam Search ($\beta=5$) pada *ML & AI Engineer*: 310 node (128 jam) vs 46 node (144 jam).
- **Speaker Notes (Pembicara 1 - Lead):** "Selain A* di 3 mode berbeda, Beam Search memberi kontrol lebar berkas beta. Terlihat pada ML Engineer, Beam hanya mengekspansi 46 node dalam 5,5 ms sebagai trade-off terhadap selisih 16 jam."

## Slide 8: Posisi Arsitektur terhadap Referensi Neural Network Zoo
- **Pesan Utama:** Mengapa *Symbolic Graph Search* lebih tepat dibanding arsitektur neural murni untuk penjaminan prasyarat kurikulum.
- **Visual / Layout:** Tabel perbandingan 2 kolom (*Symbolic Graph Search (SkillPath)* vs *MLP / RNN dari Neural Network Zoo*):
  - Penjaminan *Hard Precondition*: Dijamin 100% secara formal vs Tidak dijamin tanpa penyaring tambahan.
  - Transparansi Keputusan: Eksplisit ($g, h, f$ tiap langkah) vs *Black box* bobot tersembunyi.
  - Kebutuhan Data Urutan Historis: Tidak wajib vs Membutuhkan ribuan log riwayat belajar.
- **Speaker Notes (Pembicara 1 - Lead):** "Merujuk Neural Network Zoo, arsitektur seperti MLP atau RNN kuat untuk prediksi pola, tetapi tidak menjamin prasyarat keras dan bersifat kotak hitam. Karena itu kami memakai Graph Search di inti sistem."

## Slide 9: Arsitektur Aplikasi Web Modular & Anti-Slop UI
- **Pesan Utama:** Pemisahan tegas antara mesin pencarian (`core/`), konfigurasi teks (`ui_copy.py`), dan antarmuka Streamlit (`app.py`).
- **Visual / Layout:** Diagram blok 4 kotak horizontal: `data/processed/*.json` -> `core/ (graph_builder, heuristics, search_engine)` -> `core/ui_copy.py` -> `app.py (Streamlit + DESIGN.md)`.
- **Poin Kunci:**
  - Dirancang dengan `DESIGN.md` (kontras WCAG AA terverifikasi, tanpa *nested boxes* atau tombol palsu).
  - Teruji otomatis dengan **24 kasus uji `pytest`** (termasuk `AppTest` Streamlit), seluruhnya lulus.
- **Speaker Notes (Pembicara 1 - Lead):** "Pemisahan folder ini membuat kode inti aman dari perubahan teks UI, dan seluruh logika optimalitas serta status antarmuka sudah melewati 24 unit test dan integration test otomatis."

## Slide 10: Hasil Benchmark Empiris (Data Nyata Notebook)
- **Pesan Utama:** A* mempertahankan biaya optimal Dijkstra (0,0% gap) sembari memangkas ekspansi node 61,06% hingga 97,47%.
- **Visual / Layout:** Grafik asli `docs/assets/benchmark_nodes_expanded.png` mendominasi 65% area slide, disertai kotak ringkasan angka nyata:
  - *Data Scientist:* Dijkstra **395 node** -> A* **10 node** (reduksi **97,47%**, 3,16 ms).
  - *ML & AI Engineer:* BFS **2.268 node** (217 jam) | Dijkstra **1.908 node** (128 jam) | A* **310 node** (128 jam).
- **Speaker Notes (Pembicara 1 - Lead):** "Grafik skala logaritmik ini diambil langsung dari notebook pengujian kami. A* menyamai optimalitas biaya Dijkstra pada seluruh 5 profesi dengan memangkas hingga 97,47% node yang perlu diperiksa."

## Slide 11: Penanganan Edge Cases & Ketangguhan Sistem
- **Pesan Utama:** Sistem tidak pernah menghasilkan *crash* atau layar kosong membingungkan saat menghadapi input ekstrem.
- **Visual / Layout:** Tiga skenario ringkas berjajar:
  1. *Target Already Satisfied:* Jika skill awal sudah mencakup target, sistem memberi konfirmasi langsung tanpa ekspansi sia-sia.
  2. *Infeasible Constraints (Bottleneck Diagnostics):* Jika filter terlalu ketat, sistem melacak graf mundur dan menamai *skill* penghambat spesifik.
  3. *BFS Safety Cap:* Membatasi ekspansi BFS hingga 12.000 node agar server Streamlit Cloud tetap responsif.
- **Speaker Notes (Pembicara 1 - Lead):** "Salah satu syarat utama aplikasi layak pakai adalah kesiapan menghadapi kasus tepi. Jika pengguna mengunci filter mustahil, SkillPath melacak simpul akar yang memblokir target."

## Slide 12: Live Demo Aplikasi Web (Tangkapan Layar & Alur)
- **Pesan Utama:** Demonstrasi langsung pencarian jalur, inspeksi graf DAG, benchmark live, dan ekspor rencana.
- **Visual / Layout:** Tangkapan layar halaman utama SkillPath di Streamlit (atau cadangan tampilan 3 tab) disertai 3 nomor alur demo:
  1. Profil awal + Target profesi -> Hasil urutan modul + Ekspor `.md/.csv`.
  2. Switch ke *Jalur Termurah* + Inspeksi DAG & kurva konvergensi $h(n) \to 0$.
  3. Uji *Edge Case* filter ekstrem + Tab Benchmark live.
- **Speaker Notes (Pembicara 1 & 2):** (Pembicara 2 mengoperasikan input di layar; Pembicara 1 memandu interpretasi hasil kepada dosen penguji.)

## Slide 13: Future Roadmap & Skalabilitas Pasca-Kuliah
- **Pesan Utama:** Peta pengembangan SkillPath menuju integrasi industri dan personalisasi hibrida.
- **Visual / Layout:** Garis waktu 3 tahap (Jangka Pendek, Menengah, Lanjut):
  1. Integrasi API lowongan kerja & LMS kampus secara berkala.
  2. Integrasi estimator heuristik berbasis *MLP* (merujuk *Neural Network Zoo*) dari data historis kelulusan.
  3. Sinkronisasi jadwal belajar ke Google Calendar / `.ics` dan dukungan akun mahasiswa.
- **Speaker Notes (Pembicara 2 - Rekan):** "Ke depannya, struktur graf modular ini siap disambungkan ke API lowongan kerja nyata maupun estimator neural ketika data riwayat pembelajaran pengguna sudah terkumpul."

## Slide 14: Kesimpulan & Penutup
- **Pesan Utama:** Ringkasan pencapaian terukur SkillPath pada mata kuliah Sistem Cerdas.
- **Poin Kunci (3 poin padat):**
  1. Memodelkan 31 keahlian & 171 modul Coursera nyata menjadi DAG bebas siklus dengan pembobotan TF-IDF Scikit-learn.
  2. A* terbukti *admissible* dan konsisten memangkas 61,06% hingga 97,47% ekspansi node terhadap Dijkstra dengan 0,0% gap biaya.
  3. Seluruh artefak, 24 pengujian otomatis, dan aplikasi Streamlit siap diaudit dan dioperasikan.
- **Speaker Notes (Pembicara 2 - Rekan):** "Demikian pemaparan dan demo proyek SkillPath dari kelompok kami. Terima kasih atas perhatian Bapak/Ibu dosen dan rekan-rekan. Kami siap menerima pertanyaan dan masukan."
