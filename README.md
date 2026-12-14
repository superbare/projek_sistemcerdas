# SkillPath: Perencana Jalur Belajar & Transisi Karir Berbasis State-Space Search

**SkillPath** adalah aplikasi web interaktif untuk proyek akhir mata kuliah **Sistem Cerdas** yang menerapkan metode **Searching** (*A\* Search*, *Beam Search*, *Dijkstra*, dan *BFS*) pada *Directed Acyclic Graph* (DAG) prasyarat kompetensi dan katalog kursus nyata.

---

## Ringkasan Sistem

- **Metode AI:** Informed Search (*A\* Search* dengan heuristik *Max-Cost + Fractional Set-Cover* yang terbukti *admissible*) dan *Beam Search* berkapasitas $\beta$, dibandingkan langsung dengan *Dijkstra (UCS)* dan *BFS (Uninformed)*.
- **Basis Pengetahuan:** 31 keahlian kanonik dalam struktur DAG, 171 modul kursus terkurasi dari 3.522 katalog Coursera (`coursera_courses.csv`), dan 5 target profesi industri yang dibobotkan dengan `TfidfVectorizer` (`scikit-learn`) dari 270 lowongan kerja (`data_science_jobs.csv`).
- **Tiga Mode Optimasi:** *Jalur Tercepat* (jam belajar minimum), *Jalur Termurah* (biaya modul minimum), dan *Kesiapan Tertinggi* (prioritas relevansi kerja TF-IDF).

---

## Struktur Direktori

```text
projek_sistemcerdas/
├── app.py                            # Antarmuka web Streamlit (terpisah dari logika AI)
├── DESIGN.md                         # Spesifikasi arah visual UI (palet, tipografi, dial)
├── PRD.md                            # Product Requirements Document lengkap
├── README.md                         # Panduan instalasi, QA rekan, dan deployment
├── requirements.txt                  # Daftar dependensi Python
├── .streamlit/config.toml            # Konfigurasi tema dasar Streamlit
├── core/
│   ├── data_curator.py               # Pipeline kurasi data mentah & TF-IDF Scikit-learn
│   ├── graph_builder.py              # Loader DAG, filter batasan, & diagnostik bottleneck
│   ├── heuristics.py                 # Kompilator bitmask, fungsi biaya, & heuristik admissible
│   ├── models.py                     # Struktur data Skill, Course, RoleTarget, SearchResult
│   ├── search_engine.py              # Implementasi A*, Beam Search, Dijkstra, dan BFS
│   └── ui_copy.py                    # Pusat teks UI (aman disunting rekan tanpa ubah logika)
├── data/
│   ├── raw/                          # Dataset sumber Kaggle & dokumentasi aturan (SOURCES.md)
│   └── processed/                    # Basis pengetahuan JSON siap pakai aplikasi
├── notebooks/
│   ├── 01_data_curation_and_graph.ipynb
│   └── 02_search_benchmark_eval.ipynb
├── tests/
│   ├── test_search_engine.py         # Uji unit optimalitas, admissibility, & edge case
│   └── test_app_ui.py                # Uji integrasi antarmuka Streamlit AppTest
└── docs/
    ├── assets/                       # Grafik dan tabel CSV keluaran eksperimen notebook
    ├── LAPORAN_AKHIR.md              # Naskah laporan akhir akademik lengkap
    ├── SLIDE_BLUEPRINT.md            # Blueprint 14 slide presentasi + speaker notes
    └── PANDUAN_DEMO_PRESENTASI.md    # Runbook demo, skrip video, & bank 10 Q&A penguji
```

---

## Panduan Menjalankan Aplikasi Secara Lokal (Untuk Rekan Kelompok & Penguji)

1. **Siapkan lingkungan Python (disarankan Python 3.10+ atau 3.9+):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```
2. **Pasang seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Jalankan pengujian otomatis (opsional untuk memverifikasi mesin AI & UI):**
   ```bash
   python3 -m pytest -v tests/
   ```
4. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Aplikasi akan terbuka otomatis di peramban pada alamat `http://localhost:8501`.

---

## Panduan Revisi Ringan untuk Rekan Kelompok

- **Mengubah teks/istilah antarmuka web:** Sunting langsung [core/ui_copy.py](core/ui_copy.py). Anda tidak perlu mengubah `core/search_engine.py` atau `app.py`.
- **Memperbarui basis pengetahuan dari data mentah:** Jalankan `python3 core/data_curator.py` atau eksekusi ulang `notebooks/01_data_curation_and_graph.ipynb`.

---

## Panduan Deployment ke Streamlit Community Cloud

1. Unggah seluruh isi repositori ini (termasuk `data/processed/`, `app.py`, `core/`, `.streamlit/config.toml`, dan `requirements.txt`) ke repositori GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk menggunakan akun GitHub.
3. Klik **New app**, pilih repositori dan branch `main`, lalu isi kolom *Main file path* dengan `app.py`.
4. Klik **Deploy** dan tunggu hingga proses instalasi `requirements.txt` selesai.
5. Setelah URL publik aktif, salin tautan tersebut ke bagian atas `README.md`, laporan akhir, dan slide presentasi Sesi 15.
