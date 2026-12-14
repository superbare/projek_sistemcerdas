"""Centralized UI strings for SkillPath so wording revisions require no search-logic edits."""

# Kumpulan seluruh teks label dan pesan antarmuka agar mudah direvisi tanpa menyentuh logika AI.
APP_TITLE = "SkillPath"
APP_SUBTITLE = "Perencana jalur belajar dan transisi karir berbasis State-Space Graph Search (A* dan Beam Search)."

NAV_CONTROLS_TITLE = "Parameter Pencarian"
LABEL_TARGET_ROLE = "Target Profesi"
LABEL_PRESET_PROFILE = "Profil Awal Cepat"
LABEL_INITIAL_SKILLS = "Keahlian yang Sudah Dikuasai"
LABEL_OPTIMIZATION_MODE = "Mode Optimasi Biaya Langkah"
LABEL_HOURS_PER_WEEK = "Ketersediaan Jam Belajar per Minggu"
LABEL_FREE_ONLY = "Hanya Modul Gratis (Audit)"
LABEL_MAX_COURSE_HOURS = "Batas Maksimal Durasi per Modul (Jam)"
LABEL_BEAM_WIDTH = "Lebar Berkas Beam Search (beta)"
CTA_RUN_SEARCH = "Susun Jalur Belajar"

# Pilihan profil awal cepat untuk mempercepat simulasi dan demo di depan dosen.
PRESET_PROFILES = {
    "Kustom (Pilih Manual)": [],
    "Pemula Nol (Belum Ada Skill)": [],
    "Dasar Python & SQL": ["python_basics", "sql_basics"],
    "Lulusan Statistika & Excel": ["spreadsheet_excel", "statistics_probability", "sql_basics"],
    "Dasar Jaringan & Linux": ["linux_fundamentals", "networking_basics"],
}

# Label tampilan untuk ketiga fungsi biaya langkah pada dropdown mode optimasi.
MODE_LABELS = {
    "fastest": "Jalur Tercepat (Minim Jam Belajar)",
    "cheapest": "Jalur Termurah (Minim Biaya Modul)",
    "highest_readiness": "Kesiapan Tertinggi (Prioritas Relevansi Kerja)",
}

TAB_LABELS = [
    "Rencana Jalur & Alternatif",
    "Graf DAG & Inspeksi A*",
    "Benchmark Algoritma",
]

EMPTY_STATE_TITLE = "Belum Ada Pencarian Dijalankan"
EMPTY_STATE_BODY = (
    "Pilih target profesi, centang keahlian awal Anda, atur batasan jam atau akses gratis di panel kiri, "
    "lalu tekan tombol 'Susun Jalur Belajar' untuk memulai pencarian graf."
)

ALREADY_SATISFIED_TITLE = "Seluruh Kompetensi Inti Target Sudah Terpenuhi"
ALREADY_SATISFIED_BODY = (
    "Daftar keahlian awal Anda sudah mencakup seluruh kompetensi yang dipersyaratkan oleh target profesi ini. "
    "Anda dapat memilih target profesi lain atau mengurangi centang keahlian untuk simulasi jalur."
)

INFEASIBLE_TITLE = "Jalur Tidak Ditemukan di Bawah Batasan Aktif"
INFEASIBLE_SUGGESTION = (
    "Longgarkan batas maksimal durasi per modul atau matikan filter gratis agar modul prasyarat yang terblokir dapat diakses."
)

LOADING_MESSAGE = "Menjalankan penelusuran graf A*, Beam Search, Dijkstra, dan BFS..."

DATA_SOURCE_NOTE = (
    "Sumber data: 3.522 katalog kursus Coursera dan 270 lowongan kerja bidang data/keamanan siber (Kaggle), "
    "disaring dan dibobotkan menggunakan TF-IDF Scikit-learn."
)
