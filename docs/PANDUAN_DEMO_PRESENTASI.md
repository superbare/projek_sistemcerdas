# Panduan Demo Aplikasi & Presentasi Sesi 15 (2 Orang)

Dokumen ini menjadi pegangan operasional hari-H untuk **Pembicara 1 (Lead Builder)** dan **Pembicara 2 (Rekan Kelompok)** agar demo aplikasi berjalan lancar, pembagian bicara seimbang, dan seluruh pertanyaan penguji dapat dijawab secara akurat.

---

## 1. Live Demo Runbook (Durasi Target: 3,5 hingga 4 Menit)

**Persiapan Sebelum Giliran Tampil (5 Menit Sebelumnya):**
- Buka URL live Streamlit Community Cloud (atau cadangan lokal `streamlit run app.py` di `http://localhost:8501`).
- Pastikan kondisi awal berada pada **Empty State** (jika sudah sempat dicoba, klik tombol `Reset ke Kondisi Awal`).
- Siapkan tab cadangan yang memutar video rekaman lokal jika jaringan kampus terputus.

### Skenario A: Happy Path & Penjelasan Transparansi A* (1,5 Menit)
1. **Input di Sidebar:**
   - Target Profesi: pilih **`Machine Learning & AI Engineer`** (atau `Data Analyst` bila ingin rute ringkas 6 langkah).
   - Profil Awal Cepat: pilih **`Dasar Python & SQL`** (otomatis mencentang `Python Programming` dan `SQL Queries`).
   - Mode Optimasi: **`Jalur Tercepat (Minim Jam Belajar)`**.
   - Jam Belajar/Minggu: **`10` jam**.
2. **Eksekusi:** Klik **`Susun Jalur Belajar`**.
3. **Yang Harus Disorot ke Dosen:**
   - Sorot 4 metrik ringkas di atas (jumlah modul, total jam & estimasi minggu, biaya, dan jumlah node diekspansi A* dalam milidetik).
   - Buka salah satu expander **`Detail & alasan pemilihan modul langkah 01`**, tunjukkan bahwa sistem hanya memilih modul yang prasyaratnya sudah terpenuhi serta menampilkan skor relevansi TF-IDF dan tautan Coursera asli.
   - Klik cepat tombol **`Unduh Rencana Belajar (.md)`** atau tunjukkan kehadirannya sebagai fitur ekspor fungsional.

### Skenario B: Pergantian Batasan & Inspeksi Graf DAG (1 Menit)
1. **Ubah Parameter di Sidebar:**
   - Ubah Mode Optimasi ke **`Jalur Termurah (Minim Biaya Modul)`**, atau centang **`Hanya Modul Gratis (Audit)`**, lalu klik **`Susun Jalur Belajar`**.
   - Tunjukkan kepada penguji bagaimana total indeks biaya turun menjadi `0` sambil membandingkan tabel 3 strategi alternatif di bagian bawah Tab 1.
2. **Buka Tab 2 (`Graf DAG & Inspeksi A*`):**
   - Tunjukkan diagram DAG (node awal abu-abu pasir, node diperoleh jalur A* biru teal, target berbingkai cokelat).
   - Arahkan pandangan penguji ke grafik garis `g(n)`, `h(n)`, dan `f(n)` yang menunjukkan nilai `h(n)` turun bertahap hingga `0` saat target tercapai.

### Skenario C: Benchmark Live & Edge Case Bottleneck (1 Menit)
1. **Buka Tab 3 (`Benchmark Algoritma`):**
   - Tunjukkan tabel dan grafik perbandingan langsung antara `BFS`, `Dijkstra`, `A* Search`, dan `Beam Search` pada query aktif saat ini. Sorot selisih jumlah node yang diekspansi oleh A* dibanding Dijkstra.
2. **Uji Edge Case (*Infeasible Constraint*):**
   - Di sidebar, centang **`Hanya Modul Gratis (Audit)`** dan turunkan slider **`Batas Maksimal Durasi per Modul (Jam)`** ke **`8` jam**, lalu klik **`Susun Jalur Belajar`**.
   - Tunjukkan kotak peringatan merah tua (*Error State*) yang tidak hanya bilang "gagal", melainkan langsung mendiagnosis **`bottleneck skills`** mana yang tidak tersedia di bawah filter ekstrem tersebut.
   - Kembalikan slider ke `38` dan klik `Reset ke Kondisi Awal` jika waktu selesai.

---

## 2. Naskah Video Rekaman Cadangan (2,5 Menit)

Rekam video layar resolusi 1080p tanpa musik latar menggunakan OBS atau QuickTime dengan urutan tepat berikut sebagai cadangan mutlak apabila internet atau server Streamlit Cloud bermasalah saat sidang:
- **00:00 - 00:25:** Tampilan *Empty State* awal. Narasi: memperkenalkan SkillPath, 31 keahlian DAG, 171 modul Coursera, dan 270 lowongan kerja sumber.
- **00:25 - 01:10:** Menjalankan Skenario A (*Machine Learning & AI Engineer*, profil awal `Dasar Python & SQL`, mode *Tercepat*), membuka expander langkah 01, dan menunjukkan tabel perbandingan 3 strategi.
- **01:10 - 01:50:** Membuka Tab 2 (*Graf DAG* + grafik kurva `g(n), h(n), f(n)`) dan Tab 3 (*Benchmark Live* BFS vs Dijkstra vs A* vs Beam Search).
- **01:50 - 02:30:** Mengaktifkan *Hanya Modul Gratis* + batas durasi `8` jam untuk memperlihatkan *Edge Case Bottleneck Diagnostics*, lalu kembali ke *Reset*.

---

## 3. Panduan Presentasi Berimbang 2 Orang (Total 11 hingga 12 Menit)

| Segmen | Durasi | Pembicara | Slide | Fokus Penyampaian |
| :--- | :--- | :--- | :--- | :--- |
| Pembukaan & Masalah | 2,0 menit | **Pembicara 2 (Rekan)** | Slide 1 - 3 | Latar belakang masalah, alasan memilih *Searching*, dan konteks pengguna |
| Data & Pemodelan Graf | 2,0 menit | **Pembicara 2 (Rekan)** | Slide 4 - 5 | Kurasi data Kaggle + TF-IDF Scikit-learn dan struktur DAG 31 keahlian |
| Mesin A*, Beam & Teori | 3,0 menit | **Pembicara 1 (Lead)** | Slide 6 - 9 | Rumus $f=g+h$, bukti *admissible*, Beam Search, posisi vs *Neural Network Zoo*, arsitektur modular |
| Hasil Benchmark & Edge Case | 1,5 menit | **Pembicara 1 (Lead)** | Slide 10 - 11 | Grafik pengurangan node 61% - 97%, kelemahan BFS, dan mekanisme *bottleneck detection* |
| Live Demo Aplikasi | 3,0 menit | **Kolaborasi (2 klik / 1 narasi)** | Slide 12 | Rekan menginput skenario di laptop; Lead memandu interpretasi $g/h/f$ & benchmark |
| Roadmap & Penutup | 1,0 menit | **Pembicara 2 (Rekan)** | Slide 13 - 14 | Pengembangan pasca-kuliah, kesimpulan angka kunci, dan undangan tanya jawab |

### Skrip Transisi Antar-Pembicara
- **Rekan ke Lead (akhir Slide 5 -> Slide 6):**
  *"Setelah graf prasyarat berisi 31 keahlian dan 171 modul selesai disusun dari data Kaggle, bagaimana sistem menelusuri ribuan kombinasi agar tetap optimal tanpa memeriksa seluruh cabang? Penjelasan matematis A\* dan Beam Search akan dilanjutkan oleh rekan saya, [Nama Pembicara 1]."*
- **Lead ke Demo (akhir Slide 11 -> Slide 12):**
  *"Seluruh metrik benchmark tadi juga berjalan secara real-time di aplikasi web kami. Mari kita lihat simulasinya langsung; [Nama Pembicara 2] akan menjalankan skenario input sementara saya menjelaskan keluaran graf pencariannya."*
- **Lead ke Rekan (selesai Demo -> Slide 13):**
  *"Itulah cara SkillPath menangani rute optimal sekaligus kasus tepi batasan mustahil. Untuk penutup mengenai rencana pengembangan ke depan dan kesimpulan, saya kembalikan kepada [Nama Pembicara 2]."*

---

## 4. Ringkasan Cepat Pemahaman Sistem (Khusus untuk Rekan Kelompok)

Baca ringkasan 1 menit ini sebelum presentasi agar Anda menguasai seluruh konsep sistem tanpa perlu menghafal baris kode Python:

1. **Apa masalah yang kita selesaikan?** Mahasiswa sering bingung menentukan urutan kursus yang benar menuju profesi target karena ada syarat materi dasar (prasyarat) serta batasan waktu dan biaya.
2. **Kenapa ini metode *Searching*, bukan *Machine Learning* biasa?** Karena masalahnya mencari **urutan langkah terpendek/termurah dari titik A (skill sekarang) ke titik B (skill profesi target)** sambil mematuhi aturan prasyarat. *Machine Learning* (TF-IDF di `scikit-learn`) hanya dipakai di awal untuk memberi bobot seberapa cocok suatu kursus terhadap lowongan kerja, bukan untuk menebak urutan kursus.
3. **Bagaimana cara kerja A\* dengan bahasa sederhana?** Bayangkan navigasi peta:
   - **$g(n)$** adalah jarak (jam belajar atau biaya) yang **sudah ditempuh** dari awal sampai kursus saat ini.
   - **$h(n)$** adalah **perkiraan optimis** sisa jam/biaya minimum untuk melunasi target skill yang masih kurang. Karena perkiraan ini tidak pernah dilebih-lebihkan (*admissible*), A\* selalu berani memotong jalan buntu dan tetap menemukan rute terbaik.
4. **Bedanya dengan Dijkstra, BFS, dan Beam Search apa?**
   - **BFS:** Hanya mencari jumlah kursus paling sedikit, tidak peduli durasinya lama atau sebentar, jadi total jamnya sering boros.
   - **Dijkstra:** Selalu menemukan total jam terbaik, tetapi meraba ke segala arah tanpa petunjuk $h(n)$ sehingga memeriksa jauh lebih banyak kemungkinan.
   - **A\*:** Menemukan hasil sebaik Dijkstra, tetapi memangkas 61% hingga 97% pemeriksaan yang tidak perlu.
   - **Beam Search:** Hanya menyimpan $\beta$ kandidat terbaik di setiap langkah supaya memori super hemat dan cepat, meski kadang tidak selalu seoptimal A\*.
5. **Kalau ditanya kenapa pakai tautan *Neural Network Zoo*?** Itu referensi pembanding di Tinjauan Pustaka untuk menjelaskan mengapa arsitektur *Neural Network* (seperti MLP/RNN) tidak dipakai di mesin inti: karena jaringan saraf bersifat kotak hitam dan tidak bisa menjamin 100% aturan prasyarat keras selalu dipatuhi.

---

## 5. Bank 10 Pertanyaan Kritis Dosen Penguji & Jawaban Teknis

**1. Mengapa proyek ini memilih metode Searching (A\* / Beam Search) dan bukan Machine Learning atau LLM saja?**
- *Jawaban:* Penyusunan kurikulum menuntut jaminan kepatuhan prasyarat keras ($\text{Pre}(m) \subseteq s$) dan optimalitas biaya yang dapat dibuktikan. LLM rentan berhalusinasi terhadap prasyarat atau durasi, sementara ML murni membutuhkan data riwayat urutan belajar ribuan mahasiswa. Dengan *State-Space Search*, setiap langkah dijamin sah secara prasyarat dan alasan pemilihannya dapat diaudit lewat nilai $g(n)$, $h(n)$, dan $f(n)$.

**2. Dari mana bukti bahwa fungsi heuristik $h(s)$ di sistem ini benar-benar *admissible*?**
- *Jawaban:* Heuristik kami mengambil nilai maksimum antara *Max-Cost* ($\max_{k \in R(s)} c_{\min}(k)$) dan *Fractional Set-Cover* ($\sum_{k \in R(s)} \min_{m: k \in \text{Add}(m)} c(m) / |\text{Add}(m) \cap R(s)|$). Karena setiap modul $m$ dalam jalur optimal $P$ hanya bisa berkontribusi paling banyak $|\text{Add}(m) \cap R(s)|$ kali di penjumlahan pecahan, jumlah seluruh suku tersebut tidak pernah melampaui biaya total sebenarnya $h^*(s)$. Secara empiris, 15 skenario `pytest` juga membuktikan biaya akhir A\* selalu sama persis dengan Dijkstra (`abs=1e-5`).

**3. Apa perbedaan nyata peran A\* dan Beam Search di aplikasi ini?**
- *Jawaban:* A\* dipakai sebagai penjamin solusi **optimal** dalam ruang pencarian penuh, sedangkan Beam Search dengan lebar berkas $\beta$ mendemonstrasikan strategi **pencarian berkapasitas memori tetap $O(\beta)$**. Pada benchmark *ML & AI Engineer*, A\* memeriksa 310 node untuk mencapai 128 jam optimal, sementara Beam ($\beta=5$) hanya memeriksa 46 node dalam 5,50 ms dengan selisih +12,5% (144 jam).

**4. Bagaimana sistem mencegah terjadinya siklus (*infinite loop*) saat pencarian?**
- *Jawaban:* Ada tiga lapis pengaman: pertama, graf taksonomi keahlian divalidasi bebas siklus saat kurasi melalui `networkx.is_directed_acyclic_graph()`; kedua, operator transisi hanya memperbolehkan modul yang memberi minimal satu keahlian baru (`next_mask != state_mask`); ketiga, setiap biaya langkah dibuat positif tegas ($c(m) > 0$, termasuk tie-breaker `0.01 * hours` pada modul gratis) dan seluruh keadaan yang pernah dikunjungi dicatat di tabel `best_g`.

**5. Bagaimana jika ada dua modul yang mengajarkan skill sama dengan biaya langkah yang identik?**
- *Jawaban:* Antrean prioritas (*min-heap*) A\* menyertakan *tie-breaker* berupa nilai $h(n)$ yang lebih kecil lalu nomor urut deterministik agar urutan penelusuran tetap konsisten dan reprodusibel pada setiap eksekusi.

**6. Mengapa memakai `TfidfVectorizer` dari `scikit-learn` jika metode utamanya Searching?**
- *Jawaban:* `scikit-learn` berperan pada tahap **pembobotan pengetahuan awal (*knowledge extraction*)** sebelum pencarian dimulai, bukan sebagai prediktor rute. `TfidfVectorizer` dan *cosine similarity* menghitung kedekatan teks silabus kursus Coursera terhadap 270 deskripsi lowongan kerja nyata secara objektif, yang hasilnya menjadi parameter `role_relevance` pada mode optimasi *Kesiapan Tertinggi*.

**7. Apa kontribusi referensi *Neural Network Zoo* apabila aplikasi tidak menjalankan model jaringan saraf?**
- *Jawaban:* Referensi *Neural Network Zoo* menjadi rujukan konseptual di Bab II (Tinjauan Pustaka) dan Slide 8 untuk membandingkan paradigma *symbolic search* melawan arsitektur neural seperti *MLP* dan *RNN*. Selain menjadi dasar justifikasi pemilihan metode, taksonomi tersebut juga memetakan rencana pengembangan lanjutan berupa *MLP heuristic estimator* apabila data histori belajar mahasiswa telah tersedia.

**8. Bagaimana aplikasi menangani input pengguna yang terlalu ekstrem (misal filter mustahil terpenuhi)?**
- *Jawaban:* Ketika antrean pencarian kosong tanpa mencapai tujuan atau heuristik awal bernilai tak hingga, fungsi `diagnose_bottlenecks` menjalankan penelusuran jangkauan (*reachability fixpoint*) pada graf terfilter lalu melacak mundur ke prasyarat paling awal yang terblokir, sehingga aplikasi menampilkan pesan galat spesifik beserta daftar *bottleneck skills*.

**9. Mengapa pada hasil benchmark, BFS menghasilkan jumlah modul lebih sedikit atau sama, tetapi total jam belajarnya jauh lebih mahal?**
- *Jawaban:* Karena BFS adalah *uninformed search* yang tidak membaca bobot tepi $c(m)$. BFS berhenti seketika menemukan rute dengan jumlah langkah (*hop*) paling sedikit tanpa peduli apakah langkah tersebut memilih modul berdurasi 35 jam atau 10 jam. Pada *Data & Cloud Engineer*, BFS menemukan 8 modul berdurasi 201 jam (+60,8% lebih lama dibanding 125 jam milik A\*).

**10. Bagaimana Anda memvalidasi bahwa durasi jam dan biaya kursus tidak mengarang angka palsu?**
- *Jawaban:* Kami mematuhi prinsip transparansi data di `data/raw/SOURCES.md`: karena `coursera_courses.csv` tidak menyediakan kolom jam numerik dan harga, kami tidak memalsukan data sebagai data asli Coursera, melainkan mendefinisikan formula deterministik yang terdokumentasi dari `Difficulty Level` dan panjang deskripsi silabus asli untuk menghasilkan `estimated_hours` dan `cost_index` relatif.
