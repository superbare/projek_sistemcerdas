"""Centralized UI strings for SkillPath v2 (Machine Learning) so wording edits need no logic changes."""

# Kumpulan seluruh teks label dan pesan antarmuka (gaya Jembatan Profesional) agar mudah direvisi tanpa menyentuh logika AI.
APP_TITLE = "SkillPath"
APP_SUBTITLE = (
    "Sistem prediksi karir dan rekomendasi kursus pelengkap berbasis Supervised Machine Learning "
    "(Random Forest, Gradient Boosting, Decision Tree, serta TF-IDF & Cosine Similarity)."
)

NAV_CONTROLS_TITLE = "Profil & Parameter Model"
LABEL_PRESET_PROFILE = "Contoh Profil Cepat (Preset)"
HELP_PRESET_PROFILE = "Pilih contoh profil siap pakai untuk mengisi usia, jenjang pendidikan, keahlian, dan minat secara otomatis."
LABEL_AGE = "Usia"
HELP_AGE = "Usia Anda saat ini (rentang 18 hingga 55 tahun sesuai data latih)."
LABEL_EDUCATION = "Pendidikan Terakhir / Jenjang Saat Ini (Education)"
HELP_EDUCATION = "Pilihan mengikuti dataset latih: Bachelor's (S1), Master's (S2), dan PhD (S3). Dapat diisi oleh lulusan maupun mahasiswa tingkat akhir."
LABEL_SKILLS = "Keahlian yang Dikuasai (Skills)"
HELP_SKILLS = "Pilih satu atau lebih keahlian teknis/non-teknis yang sudah Anda kuasai."
LABEL_INTERESTS = "Minat Karir (Interests)"
HELP_INTERESTS = "Pilih bidang karir yang paling Anda minati."
LABEL_MODEL_CHOICE = "Model Klasifikasi Utama"
HELP_MODEL_CHOICE = "Random Forest adalah model utama (akurasi validasi tertinggi dan paling stabil); dua model lain tersedia sebagai pembanding."
LABEL_FREE_ONLY = "Hanya Kursus Gratis (Audit)"
LABEL_MAX_COURSE_HOURS = "Batas Maksimal Durasi Kursus (Jam)"
HELP_MAX_COURSE_HOURS = "Saring kursus Coursera berdasarkan estimasi durasi belajar (6 hingga 38 jam)."

CTA_RUN_PREDICT = "Prediksi Karir & Rekomendasi"
CTA_RESET = "Reset ke Kondisi Awal"
CTA_EXAMPLE = "Jalankan Prediksi Contoh Sekarang"

DEFAULT_PRESET_KEY = "Calon Data Scientist / Analyst"

MODEL_LABELS = {
    "random_forest": "Random Forest (Model Utama - Bagging)",
    "gradient_boosting": "Gradient Boosting (Pembanding - Boosting)",
    "decision_tree": "Decision Tree (Pembanding - Pohon Tunggal)",
}

PRESET_PROFILES = {
    "Kustom (Pilih Manual)": {
        "age": 26,
        "education": "Bachelor's",
        "skills": [],
        "interests": [],
    },
    "Calon Data Scientist / Analyst": {
        "age": 25,
        "education": "Bachelor's",
        "skills": ["Python", "SQL", "Data Analysis", "Statistics"],
        "interests": ["Data Science", "Analytics"],
    },
    "Calon ML / AI Engineer": {
        "age": 27,
        "education": "Master's",
        "skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow"],
        "interests": ["AI", "Technology"],
    },
    "Calon Software / Web Developer": {
        "age": 24,
        "education": "Bachelor's",
        "skills": ["HTML", "CSS", "JavaScript", "React"],
        "interests": ["Web Development", "Software Development"],
    },
    "Calon Cybersecurity & Cloud Engineer": {
        "age": 29,
        "education": "Bachelor's",
        "skills": ["Network Security", "Linux", "Python", "Cloud Computing"],
        "interests": ["Cybersecurity", "Technology"],
    },
    "Calon UX / Graphic Designer": {
        "age": 24,
        "education": "Bachelor's",
        "skills": ["Graphic Design", "UI/UX", "Prototyping", "Adobe Creative Suite"],
        "interests": ["Design", "Digital Media"],
    },
    "Calon Digital Marketer": {
        "age": 28,
        "education": "Bachelor's",
        "skills": ["Digital Marketing", "SEO", "Content Creation", "Social Media"],
        "interests": ["Marketing", "Communications"],
    },
}

TAB_LABELS = [
    "Prediksi Karir & Kursus",
    "Faktor Penentu (Feature Importance)",
    "Benchmark & Audit Dataset",
]

EMPTY_STATE_TITLE = "Mulai Pemetaan Karir"
EMPTY_STATE_BODY = (
    "Pilih Contoh Profil Cepat (Preset) atau isi profil Anda di panel kiri, "
    "lalu tekan 'Prediksi Karir & Rekomendasi' untuk melihat hasil."
)
EXPLAIN_EMPTY_DATASET = (
    "Dataset utama 'AI-based Career Recommendation System' (200 baris mentah Kaggle) telah diaudit: "
    "blok CandidateID 101-200 dibuang karena konflik label siklik, menyisakan 100 Data Latih Valid (Clean Dataset) "
    "dengan 61 profil unik, 0 konflik label, dan 32 profesi dalam 8 domain karir. "
    "Katalog kursus berasal dari 3.522 kursus Coursera yang dikurasi menjadi 526 kursus unik."
)

EMPTY_INPUT_TITLE = "Profil Belum Lengkap untuk Diprediksi"

NO_COURSES_TITLE = "Tidak Ada Kursus Coursera yang Memenuhi Filter Aktif"
NO_COURSES_SUGGESTION = (
    "Longgarkan batas maksimal durasi kursus atau matikan opsi 'Hanya Kursus Gratis (Audit)' "
    "agar kursus penutup kesenjangan keahlian dapat ditampilkan."
)

LOADING_MESSAGE = "Menjalankan model klasifikasi dan pencocokan kursus Coursera..."
