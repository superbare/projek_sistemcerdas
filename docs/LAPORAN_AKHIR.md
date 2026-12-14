# LAPORAN AKHIR PROYEK SISTEM CERDAS

**Judul Proyek:** SkillPath: Sistem Perencana Jalur Belajar dan Transisi Karir Berbasis *State-Space Graph Search* (A\* dan Beam Search)  
**Metode Knowledge Base:** Searching  
**Kelompok:** 2 Mahasiswa (Sesi ke-15)

---

## Abstrak

Perencanaan pembelajaran mandiri bagi mahasiswa dan pencari kerja di bidang teknologi sering terhambat oleh peta jalan statis yang mengabaikan kompetensi awal pengguna, ketergantungan prasyarat materi, serta batasan waktu dan biaya. Laporan ini memaparkan perancangan, implementasi, dan evaluasi **SkillPath**, sebuah aplikasi web berbasis metode *Searching* dalam kecerdasan buatan yang menyusun urutan modul pembelajaran optimal menuju target profesi industri. Basis pengetahuan dibangun dari 3.522 katalog kursus Coursera dan 270 deskripsi lowongan kerja dari Kaggle yang diproses menggunakan `TfidfVectorizer` dan *cosine similarity* (`scikit-learn`) ke dalam struktur *Directed Acyclic Graph* (DAG) berisi 31 keahlian kanonik, 38 relasi prasyarat, 171 modul terkurasi, dan 5 target profesi. Mesin pencarian mengimplementasikan **A\* Search** menggunakan fungsi heuristik *admissible* berbasis batas bawah *Max-Cost* dan *Fractional Set-Cover*, didampingi **Beam Search** untuk alternatif memori terbatas serta pembanding **Dijkstra (UCS)** dan **BFS**. Pengujian otomatis pada 24 kasus uji `pytest` (termasuk pengujian integrasi antarmuka `AppTest` Streamlit) memverifikasi kebenaran prasyarat dan optimalitas rute. Hasil *benchmark* empiris di seluruh 5 target profesi menunjukkan bahwa A\* menghasilkan biaya solusi identik dengan Dijkstra (0,0% *optimality gap*) sekaligus memangkas jumlah ekspansi node sebesar 61,06% hingga 97,47% dengan waktu eksekusi 1,25 ms hingga 35,22 ms.

---

## Bab I: Pendahuluan

### 1.1 Latar Belakang
Ketersediaan platform pembelajaran daring (*Massive Open Online Courses*) memberi akses terhadap ribuan materi teknis di bidang analisis data, rekayasa perangkat lunak, kecerdasan buatan, dan keamanan siber. Meskipun materi melimpah, mahasiswa tingkat akhir maupun pencari kerja sering menghadapi tiga kendala praktis saat menyusun rencana belajar mandiri:
1. **Ketergantungan prasyarat yang tersembunyi:** Mengambil kursus tingkat lanjut seperti jaringan saraf tiruan atau *cloud security* tanpa penguasaan fondasi aljabar linear, statistika, atau jaringan komputer menurunkan efektivitas belajar.
2. **Peta jalan belajar yang bersifat statis:** Artikel atau daftar kurikulum populer menyamaratakan seluruh pembelajar, tanpa memperhitungkan keahlian yang sudah dikuasai pengguna sejak awal.
3. **Pertukaran antara waktu, biaya, dan relevansi industri:** Pembelajar dengan keterbatasan waktu mingguan atau anggaran memerlukan urutan modul yang berbeda dari pembelajar yang mengejar kedalaman materi dengan anggaran fleksibel.

Permasalahan ini bukan sekadar pencarian kata kunci atau rekomendasi berbasis popularitas, melainkan persoalan **pencarian jalur dalam ruang keadaan (*State-Space Pathfinding*)** yang terikat pada prasyarat (*preconditions*) dan fungsi biaya multi-kriteria.

### 1.2 Rumusan Masalah
1. Bagaimana memodelkan taksonomi keahlian, prasyarat kompetensi, katalog kursus nyata, dan profil lowongan kerja industri ke dalam struktur graf berarah asiklik (DAG) yang bebas siklus?
2. Bagaimana merancang fungsi heuristik $h(s)$ yang terbukti *admissible* agar algoritma **A\* Search** menjamin jalur pembelajaran optimal sekaligus memangkas ruang pencarian dibandingkan algoritma tak-terpandu?
3. Bagaimana menyediakan antarmuka web interaktif yang transparan dalam menampilkan jejak keputusan algoritma ($f(n) = g(n) + h(n)$), menangani *edge case* batasan mustahil, dan membandingkan performa algoritma secara langsung?

### 1.3 Batasan Masalah
- Basis pengetahuan difokuskan pada 31 keahlian kanonik dan 5 target profesi teknologi (*Data Analyst*, *Data Scientist*, *Machine Learning & AI Engineer*, *Data & Cloud Engineer*, dan *Cyber Security Analyst*) yang disaring dari dua dataset publik Kaggle.
- Karena dataset kursus mentah tidak menyediakan kolom durasi jam numerik maupun harga langganan aktual, atribut `estimated_hours` dan `cost_index` diturunkan secara deterministik dari tingkat kesulitan dan panjang silabus sebagaimana didokumentasikan pada `data/raw/SOURCES.md`.
- Aplikasi dibangun sebagai aplikasi web ringan berbasis Python dan Streamlit tanpa integrasi API berbayar eksternal.

### 1.4 Tujuan & Manfaat
- Menghasilkan mesin pencarian jalur belajar deterministik berbasis *A\* Search* dan *Beam Search* yang prasyarat, fungsi biaya, dan alasan pemilihan tiap langkahnya dapat diaudit langsung oleh pengguna dan dosen penguji.
- Menyediakan perbandingan empiris antara *BFS*, *Dijkstra*, *A\**, *Weighted A\**, dan *Beam Search* pada data nyata.
- Memberikan alat bantu perencanaan belajar siap pakai lengkap dengan ekspor rencana ke Markdown dan CSV.

---

## Bab II: Tinjauan Pustaka

### 2.1 Sistem Berbasis Pengetahuan & Metode Searching
Dalam kecerdasan buatan klasik, agen berbasis pengetahuan memecahkan masalah terstruktur dengan merepresentasikan dunia sebagai ruang keadaan (*state space*) yang terdiri atas keadaan awal $s_0$, operator aksi dengan prasyarat dan efek transisi, fungsi biaya langkah $c(m) > 0$, serta uji tujuan (*goal test*). Berbeda dari metode *uninformed search* seperti **Breadth-First Search (BFS)** yang menelusuri graf lapis demi lapis tanpa memperhatikan bobot biaya, serta **Dijkstra (Uniform-Cost Search)** yang hanya mempertimbangkan biaya terakumulasi $g(n)$, pendekatan *informed search* memanfaatkan pengetahuan domain melalui fungsi estimasi heuristik $h(n)$.

### 2.2 Algoritma A\* Search dan Syarat Admissibility
Algoritma **A\* Search** mengevaluasi setiap simpul kandidat menggunakan fungsi:
$$f(n) = g(n) + h(n)$$
di mana $g(n)$ adalah biaya nyata dari keadaan awal ke keadaan $n$, dan $h(n)$ adalah estimasi biaya sisa menuju keadaan tujuan. Sebuah fungsi heuristik $h(n)$ dinyatakan *admissible* apabila tidak pernah melebihi biaya sisa optimal sebenarnya $h^*(n)$ untuk setiap keadaan $n$, yaitu $0 \le h(n) \le h^*(n)$. Pada graf dengan biaya langkah positif tegas dan mekanisme pembaruan jarak terpendek (*reopening* jika ditemukan $g$ yang lebih rendah), sifat *admissible* menjamin A\* selalu menemukan jalur solusi dengan biaya total minimum.

### 2.3 Beam Search pada Ruang Pencarian Terbatas
**Beam Search** merupakan variasi pencarian berbasis heuristik yang membatasi ukuran memori dengan hanya mempertahankan paling banyak $\beta$ (*beam width*) keadaan terbaik pada setiap tingkat kedalaman berdasarkan skor $f(n)$. Pendekatan ini memangkas kompleksitas memori menjadi $O(\beta)$ dan mempercepat waktu eksekusi pada ruang bercabang besar, dengan konsekuensi tidak lagi menjamin optimalitas global apabila jalur optimal sempat tereliminasi di luar lebar berkas $\beta$.

### 2.4 Pembobotan Teks Kompetensi dengan TF-IDF (Scikit-learn)
Untuk menghubungkan teks deskripsi kursus dan deskripsi lowongan kerja secara objektif tanpa pembobotan manual yang subjektif, digunakan representasi *Term Frequency-Inverse Document Frequency* (`TfidfVectorizer`) dan metrik kemiripan kosinus (`cosine_similarity`) dari pustaka resmi `scikit-learn` (`https://scikit-learn.org/stable/`). Pendekatan ini mengubah dokumen kursus dan korpus lowongan menjadi vektor berdimensi seragam untuk mengukur seberapa kuat suatu modul belajar relevan terhadap target profesi tertentu.

### 2.5 Posisi Komparatif terhadap Arsitektur Neural Network Zoo
Merujuk pada taksonomi arsitektur jaringan saraf tiruan di *The Asimov Institute Neural Network Zoo* (`https://www.asimovinstitute.org/neural-network-zoo`), model pembelajaran berbasis bobot terlatih seperti *Multilayer Perceptron (MLP)*, *Recurrent Neural Network (RNN/LSTM)*, atau *Autoencoder* unggul dalam mengenali pola statistik implisit pada data berdimensi tinggi. Namun, untuk kasus **perencanaan jalur kurikulum yang terikat prasyarat keras (*hard preconditions*)**, arsitektur jaringan saraf murni memiliki tiga keterbatasan:
1. Tidak menjamin kepatuhan mutlak terhadap urutan prasyarat $\text{Pre}(m) \subseteq s$ tanpa modul penyaring simbolik tambahan.
2. Bersifat *black box* sehingga sulit menunjukkan alasan matematis langkah demi langkah seperti $f(n) = g(n) + h(n)$.
3. Memerlukan dataset urutan jalur belajar historis berlabel (*sequential ground truth*) dalam jumlah besar, yang tidak tersedia pada dataset katalog kursus umum.

Oleh karena itu, SkillPath memilih arsitektur **Symbolic State-Space Search** sebagai mesin inti, dan menempatkan model *MLP* dari taksonomi *Neural Network Zoo* pada peta jalan pengembangan masa depan sebagai estimator heuristik sekunder apabila data riwayat pembelajar telah tersedia.

### 2.6 Pemetaan Lengkap 5 Referensi Wajib Dosen
1. **`kaggle.com`:** Sumber dataset katalog 3.522 kursus Coursera dan 270 lowongan kerja industri.
2. **`scikit-learn.org/stable/`:** Implementasi `TfidfVectorizer` dan `cosine_similarity` untuk pemetaan kompetensi dan bobot relevansi kerja.
3. **`asimovinstitute.org/neural-network-zoo`:** Landasan komparasi teoritis mengapa *Graph Search* lebih tepat dibanding arsitektur neural murni untuk penjaminan prasyarat dan auditabilitas.
4. **`medium.com`:** Rujukan praktik rekayasa struktur graf asiklik dengan Python `networkx`, optimasi representasi bitmask untuk A\*, serta pengelolaan *session state* Streamlit.
5. **`streamlit.io`:** Kerangka kerja utama pembangunan antarmuka web interaktif, grafik Altair/Graphviz, dan deployment *cloud*.

---

## Bab III: Metodologi & Arsitektur Sistem

### 3.1 Alur Pengolahan Data & Konstruksi Knowledge Base
Seluruh data mentah di `data/raw/` diproses secara reprodusibel oleh modul `core/data_curator.py` (didokumentasikan dalam `notebooks/01_data_curation_and_graph.ipynb`):
1. **Penyaringan Kualitas:** Dari 3.522 kursus mentah, disaring baris dengan tingkat kesulitan terkalibrasi (`Beginner`, `Conversant`, `Intermediate`, `Advanced`), rating minimal `4.0`, bebas cacat karakter `?`, dan bebas duplikasi nama, menghasilkan **3.105 kursus layak**.
2. **Pemetaan Keahlian & Enrichmen Multi-Skill:** Sebanyak **31 keahlian kanonik** dibagi ke dalam 5 kategori (*Foundations*, *Data & Analytics*, *Machine Learning & AI*, *Data Engineering & Cloud*, dan *Cyber Security*) dengan **38 tepi prasyarat**. Validasi dengan `networkx.is_directed_acyclic_graph()` memastikan graf 100% bebas siklus. Menggunakan pencocokan kata kunci dan kemiripan kosinus TF-IDF, dipilih **171 modul terkurasi** di mana **74 modul** di antaranya mencakup 2 hingga 3 keahlian terkait (*multi-skill courses*).
3. **Derivasi Atribut Biaya & Waktu:**
   - `estimated_hours` = $6 + \min(26, \lfloor \text{jumlah\_kata\_deskripsi} / 10 \rfloor) + \text{offset\_kesulitan}$ (dengan offset `Beginner=0`, `Conversant=1`, `Intermediate=3`, `Advanced=5`), menghasilkan rentang 6 hingga 37 jam.
   - `cost_index`: `Beginner` dan `Conversant` dipetakan ke tier `Gratis (Audit)` (`0`), `Intermediate` ke `Sertifikat Menengah` (`40`), dan `Advanced` ke `Spesialisasi Lanjutan` (`60`).

### 3.2 Formulasi Matematis State Space & Heuristik Admissible
Setiap himpunan keahlian $s \subseteq \mathcal{K}$ dikompilasi ke dalam bilangan bulat **bitmask** 31-bit agar operasi uji prasyarat `(state & pre_mask) == pre_mask`, transisi `state | add_mask`, dan uji tujuan `(state & target_mask) == target_mask` berjalan dalam kompleksitas waktu $O(1)$.

Tiga fungsi biaya langkah positif tegas $c(m) > 0$ disediakan sesuai kebutuhan pengguna:
- **Jalur Tercepat:** $c_{\text{time}}(m) = \text{hours}(m)$
- **Jalur Termurah:** $c_{\text{cost}}(m) = \text{cost\_index}(m) + 0.01 \cdot \text{hours}(m)$
- **Kesiapan Tertinggi:** $c_{\text{rel}}(m) = \frac{\text{hours}(m)}{1 + 4.0 \cdot \text{rel}(m, T)}$

Untuk himpunan keahlian target tersisa $R(s) = T \setminus s$, didefinisikan heuristik gabungan:
$$h_{\text{adm}}(s) = \max\left(\max_{k \in R(s)} c_{\min}(k),\; \sum_{k \in R(s)} \min_{m:\; k \in \text{Add}(m)} \frac{c(m)}{|\text{Add}(m) \cap R(s)|}\right)$$

**Bukti Matematis Admissibility:** Misalkan $P = (m_1, \dots, m_r)$ adalah sembarang urutan modul valid dari keadaan $s$ menuju tujuan dengan biaya total $h^*(s) = \sum_{i=1}^r c(m_i)$. Pertama, setiap $k \in R(s)$ wajib dicakup oleh minimal satu modul di $P$, sehingga $c_{\min}(k) \le h^*(s)$ dan nilai maksimumnya $\max_{k \in R(s)} c_{\min}(k) \le h^*(s)$. Kedua, jika tiap $k \in R(s)$ memilih modul $m_{i(k)} \in P$ yang mengajarkannya, tiap modul $m_i \in P$ muncul di penjumlahan paling banyak $|\text{Add}(m_i) \cap R(s)|$ kali sehingga total pecahan $\le \sum_{i=1}^r c(m_i) = h^*(s)$. Karena kedua suku bernilai $\le h^*(s)$, maka nilai maksimum keduanya selalu memenuhi $0 \le h_{\text{adm}}(s) \le h^*(s)$.

### 3.3 Arsitektur Perangkat Lunak Modular
Struktur aplikasi memisahkan lapisan basis data (`data/processed/`), mesin pencarian murni (`core/graph_builder.py`, `core/heuristics.py`, `core/search_engine.py`), pusat teks antarmuka (`core/ui_copy.py`), dan penyajian Streamlit (`app.py`). Pemisahan ini memudahkan anggota tim non-coding untuk meninjau aplikasi dan menyunting istilah antarmuka di `core/ui_copy.py` tanpa risiko mengganggu logika pencarian.

---

## Bab IV: Implementasi, Pengujian, & Analisis Hasil

### 4.1 Verifikasi Kebenaran & Keamanan Edge Case (`pytest`)
Seluruh modul diuji menggunakan 24 skenario pengujian otomatis (`tests/test_search_engine.py` dan `tests/test_app_ui.py`), yang seluruhnya lulus (**24 passed in 1.70s**):
- **Validasi DAG:** Memastikan 31 simpul dan 38 tepi bebas siklus.
- **Uji Optimalitas & Admissibility:** Di seluruh 15 kombinasi (5 target profesi $\times$ 3 mode optimasi), total biaya A\* Search tepat menyamai Dijkstra (`abs=1e-5`), jumlah node diekspansi A\* selalu lebih kecil atau sama dengan Dijkstra, seluruh langkah memenuhi prasyarat sebelum diambil, dan nilai $h(n)$ di setiap langkah selalu $\le h^*(n)$.
- **Uji Edge Cases:** Memverifikasi status *Already Satisfied* ($T \subseteq s_0$), deteksi *bottleneck skills* saat batasan filter mustahil terpenuhi (`free_only=True` dan `max_course_hours=10`), batas pengaman iterasi BFS agar tidak mengalami *timeout*, serta pengujian end-to-end antarmuka menggunakan `streamlit.testing.v1.AppTest`.

### 4.2 Hasil Benchmark Empiris Antar-Algoritma
Pengujian dilakukan pada kondisi awal kosong ($s_0 = \emptyset$) dan mode *Jalur Tercepat* di `notebooks/02_search_benchmark_eval.ipynb` (data tersimpan di `docs/assets/benchmark_results.csv`):

| Target Profesi | BFS Nodes (Jam / Gap) | Dijkstra Nodes (Jam) | A\* Nodes (Jam / Gap / Waktu) | Reduksi Node A\* vs Dijkstra | Beam ($\beta=5$) Nodes (Jam / Gap / Waktu) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Data Analyst** | 127 (99 jam / +15,12%) | 291 (86 jam) | **29** (86 jam / 0,0% / 4,10 ms) | **90,03%** | 28 (86 jam / 0,0% / 3,65 ms) |
| **Data Scientist** | 353 (113 jam / +29,89%) | 395 (87 jam) | **10** (87 jam / 0,0% / 3,16 ms) | **97,47%** | 29 (87 jam / 0,0% / 4,87 ms) |
| **ML & AI Engineer** | 2.268 (217 jam / +69,53%) | 1.908 (128 jam) | **310** (128 jam / 0,0% / 35,22 ms) | **83,75%** | 46 (144 jam / +12,50% / 5,50 ms) |
| **Data & Cloud Engineer** | 203 (201 jam / +60,80%) | 208 (125 jam) | **81** (125 jam / 0,0% / 8,48 ms) | **61,06%** | 36 (125 jam / 0,0% / 5,04 ms) |
| **Cyber Security Analyst** | 58 (134 jam / +25,23%) | 90 (107 jam) | **8** (107 jam / 0,0% / 1,25 ms) | **91,11%** | 23 (107 jam / 0,0% / 1,72 ms) |

![Perbandingan Jumlah Node Diekspansi per Algoritma](assets/benchmark_nodes_expanded.png)

### 4.3 Analisis Hasil Pengujian
1. **Bukti Empiris Keunggulan A\* Search:** Pada seluruh target profesi, A\* menemukan biaya total yang identik dengan Dijkstra (0,0% gap optimalitas) namun memangkas jumlah ekspansi node sebesar **61,06% hingga 97,47%**. Penghematan terbesar terlihat pada *Data Scientist* (dari 395 node turun menjadi hanya 10 node).
2. **Kelemahan BFS pada Graf Berbobot:** Karena BFS hanya meminimalkan jumlah langkah (*hop*), BFS sering memilih modul berdurasi panjang (misalnya pada *ML & AI Engineer* menghasilkan 9 modul berdurasi 217 jam dibanding 128 jam pada A\*, atau gap biaya +69,53%).
3. **Trade-off Beam Search ($\beta=5$):** Pada ruang pencarian bercabang luas seperti *ML & AI Engineer*, Beam Search memangkas ekspansi menjadi hanya 46 node (5,50 ms, jauh lebih kecil dari 310 node pada A\*) dengan mengorbankan optimalitas biaya sebesar +12,50% (144 jam dibanding 128 jam). Hasil ini memvalidasi secara nyata teori pertukaran antara efisiensi memori/waktu dan jaminan optimalitas.
4. **Perbedaan Nyata Antar-Mode Optimasi:** Pada *Data Analyst* (`docs/assets/mode_comparison.csv`), mode *Jalur Tercepat* memilih 6 modul (86 jam, indeks biaya 40), mode *Jalur Termurah* menekan indeks biaya menjadi 0 (87 jam, seluruhnya modul audit gratis), sedangkan mode *Kesiapan Tertinggi* memadatkan jalur menjadi 5 modul dengan rata-rata skor relevansi TF-IDF tertinggi sebesar 0,1716.

### 4.4 Verifikasi Antarmuka & Standar Anti-Slop
Antarmuka Streamlit (`app.py`) dirancang berdasarkan `DESIGN.md` dengan rasio kontras teks terverifikasi oleh skrip `contrast-check.py` (minimal 5,02:1 pada aksen tombol dan 15,14:1 untuk teks utama pada latar `#F7F5F0`, seluruhnya lolos WCAG AA). Seluruh transisi status antarmuka (*Empty State*, *Already Satisfied*, *Infeasible Bottleneck Error*, *Happy Path*, dan dua tombol ekspor unduhan) telah diuji melalui `AppTest` tanpa pengecualian galat. Karena koneksi remote debugging peramban Chrome tidak tersedia pada lingkungan pengujian terminal, pemeriksaan tampilan visual di peramban dilakukan melalui tinjauan CSS responsif dan disarankan diuji ulang secara visual saat gladi bersih pada perangkat laptop serta ponsel anggota tim.

---

## Bab V: Kesimpulan & Pengembangan ke Depan

### 5.1 Kesimpulan
1. Pemodelan kurikulum sebagai *State-Space Search* pada DAG berbasis bitmask berhasil menyatukan 31 keahlian kanonik dan 171 modul Coursera nyata ke dalam sistem pencari jalur belajar yang transparan dan cepat (di bawah 40 ms untuk A\*).
2. Heuristik gabungan *Max-Cost + Fractional Set-Cover* terbukti secara matematis maupun empiris bersifat *admissible*, mempertahankan 0,0% gap optimalitas terhadap Dijkstra sekaligus memangkas 61,06% hingga 97,47% ekspansi node.
3. Pemisahan tegas antara logika AI (`core/`), konfigurasi teks UI (`core/ui_copy.py`), dan antarmuka Streamlit (`app.py`) memungkinkan kerja tim 2 orang berjalan efektif dengan beban QA terukur.

### 5.2 Pengembangan ke Depan (*Future Roadmap*)
- **Integrasi API Lowongan Kerja & Katalog Kursus Real-Time:** Menggantikan pembacaan CSV statis dengan pembaruan berkala dari API portal kerja dan platform LMS kampus untuk menyesuaikan bobot kompetensi terhadap tren industri.
- **Estimator Heuristik Hibrida Berbasis Neural Network:** Mengacu pada *Neural Network Zoo*, melatih model *MLP* pada data historis kelulusan mahasiswa untuk memprediksi probabilitas keberhasilan tiap modul sebagai komponen biaya tambahan.
- **Penjadwalan Kalender Personal:** Mengintegrasikan hasil rencana mingguan ke Google Calendar / format `.ics` otomatis.

---

## Daftar Pustaka

1. Ananda Analytics. *Data Science & Cyber Security Job Postings (`data_science_jobs.csv`)*. Tersedia di: https://github.com/ananda-analytics/job-posting-analysis/blob/main/data_science_jobs.csv
2. Asimov Institute. *The Neural Network Zoo*. Tersedia di: https://www.asimovinstitute.org/neural-network-zoo/
3. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107. Tersedia di: https://ieeexplore.ieee.org/document/4082128
4. Kaggle. *Portal Dataset Terbuka (Coursera Course Dataset & Data Science Job Postings)*. Tersedia di: https://www.kaggle.com/
5. MainakRepositor. *Datasets Mirror (`Coursera.csv`)*. Tersedia di: https://github.com/MainakRepositor/Datasets/blob/master/Coursera.csv
6. Medium. *Publikasi Teknis Algoritma A\* Pathfinding dan Pemodelan Graf Python*. Tersedia di: https://medium.com/
7. NetworkX Developers. *Directed Acyclic Graphs (DAG) Reference*. Tersedia di: https://networkx.org/documentation/stable/reference/algorithms/dag.html
8. Pedregosa, F., Varoquaux, G., Gramfort, A., dkk. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830. Tersedia di: https://www.jmlr.org/papers/v12/pedregosa11a.html
9. Python Software Foundation. *heapq: Heap Queue Algorithm Documentation*. Tersedia di: https://docs.python.org/3/library/heapq.html
10. Scikit-learn Developers. *Cosine Similarity API Reference*. Tersedia di: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
11. Scikit-learn Developers. *TfidfVectorizer API Reference*. Tersedia di: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
12. SkillPath Project Repository. *Kode Sumber, Notebook, Pengujian, dan Dokumentasi*. Tersedia di: https://github.com/superbare/projek_sistemcerdas
13. Streamlit Inc. *Streamlit Official Documentation*. Tersedia di: https://docs.streamlit.io/
