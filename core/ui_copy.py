"""Centralized UI strings for SkillPath v2 (Machine Learning) so wording edits need no logic changes."""

# Kumpulan seluruh teks label dan pesan antarmuka agar mudah direvisi tanpa menyentuh logika AI.
APP_TITLE = "SkillPath"
APP_SUBTITLE = (
    "Sistem prediksi karir dan rekomendasi kursus pelengkap berbasis Supervised Machine Learning "
    "(Decision Tree, Random Forest, dan Gradient Boosting)."
)

NAV_CONTROLS_TITLE = "Profil & Parameter Model"
LABEL_PRESET_PROFILE = "Profil Cepat (Preset)"
LABEL_AGE = "Usia"
LABEL_EDUCATION = "Pendidikan Terakhir"
LABEL_SKILLS = "Keahlian yang Dikuasai"
LABEL_INTERESTS = "Minat Karir"
LABEL_MODEL_CHOICE = "Model Klasifikasi Utama"
LABEL_FREE_ONLY = "Hanya Kursus Gratis (Audit)"
LABEL_MAX_COURSE_HOURS = "Batas Maksimal Durasi Kursus (Jam)"

CTA_RUN_PREDICT = "Prediksi Karir & Rekomendasi"
CTA_RESET = "Reset ke Kondisi Awal"
CTA_EXAMPLE = "Jalankan Prediksi Contoh Sekarang"

DEFAULT_PRESET_KEY = "Calon Data Scientist / Analyst"

MODEL_LABELS = {
    "random_forest": "Random Forest (Ensemble Bagging)",
    "gradient_boosting": "Gradient Boosting (Ensemble Boosting)",
    "decision_tree": "Decision Tree (Baseline Pohon Tunggal)",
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
    "Interpretabilitas & Feature Importance",
    "Benchmark & Audit Dataset",
]

EMPTY_STATE_TITLE = "Belum Ada Prediksi Dijalankan"
EMPTY_STATE_BODY = (
    "Pilih profil cepat atau isi usia, pendidikan, keahlian, serta minat Anda di panel kiri, "
    "lalu tekan tombol 'Prediksi Karir & Rekomendasi' untuk menjalankan klasifikasi Machine Learning."
)

EMPTY_INPUT_TITLE = "Profil Belum Lengkap untuk Diprediksi"

NO_COURSES_TITLE = "Tidak Ada Kursus Coursera yang Memenuhi Filter Aktif"
NO_COURSES_SUGGESTION = (
    "Longgarkan batas maksimal durasi kursus atau matikan opsi 'Hanya Kursus Gratis (Audit)' "
    "agar kursus penutup kesenjangan keahlian dapat ditampilkan."
)

LOADING_MESSAGE = "Menjalankan model klasifikasi dan pencocokan kursus Coursera..."

DATA_SOURCE_NOTE = (
    "Sumber data: dataset Kaggle 'AI-based Career Recommendation System' (200 baris mentah; "
    "100 profil konsisten setelah audit anomali) dan katalog Coursera 'coursera_courses.csv' (3.522 baris mentah)."
)
