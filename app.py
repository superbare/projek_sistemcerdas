from io import StringIO
from pathlib import Path
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from core import ui_copy
from core.course_recommender import CourseRecommender
from core.ml_models import PredictionResult, RecommendedCourse
from core.ml_pipeline import CareerPredictor


# [SUMBER DATA] Lokasi dataset mentah Kaggle dan artefak model ML terlatih.
ROOT_DIR = Path(__file__).resolve().parent
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_CAREER_CSV = ROOT_DIR / "data" / "raw" / "career_recommendation.csv"
RAW_COURSERA_CSV = ROOT_DIR / "data" / "raw" / "coursera_courses.csv"

st.set_page_config(
    page_title="SkillPath | Prediksi Karir Berbasis Machine Learning",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Menyuntikkan gaya CSS sesuai spesifikasi DESIGN.md (palet, tipografi, border datar, responsif mobile).
def _inject_design_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #182026;
        }
        .stApp {
            background-color: #F7F5F0;
        }
        h1, h2, h3, .sp-serif {
            font-family: 'Source Serif 4', Georgia, serif;
            color: #182026;
            letter-spacing: -0.01em;
        }
        .sp-mono {
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
        }
        .sp-header {
            border-bottom: 1px solid #D6D1C7;
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
        }
        .sp-kicker {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #164E63;
            margin-bottom: 0.25rem;
        }
        .sp-subtitle {
            color: #4A5560;
            font-size: 1rem;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        .sp-step-row {
            background-color: #FFFFFF;
            border: 1px solid #D6D1C7;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .sp-step-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.75rem;
        }
        .sp-step-left {
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            min-width: 0;
            flex: 1 1 320px;
        }
        .sp-step-idx {
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 600;
            font-size: 0.9rem;
            background-color: #164E63;
            color: #FFFFFF;
            border-radius: 4px;
            padding: 0.25rem 0.55rem;
            flex-shrink: 0;
        }
        .sp-step-idx-accent {
            background-color: #B45309;
        }
        .sp-step-title {
            font-weight: 600;
            font-size: 1.03rem;
            color: #182026;
            margin: 0;
        }
        .sp-step-meta {
            color: #4A5560;
            font-size: 0.88rem;
            margin-top: 0.2rem;
        }
        .sp-step-metrics {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.85rem;
            color: #182026;
            text-align: right;
            flex-shrink: 0;
        }
        .sp-tag {
            display: inline-block;
            background-color: #EFECE4;
            color: #182026;
            border: 1px solid #D6D1C7;
            border-radius: 4px;
            padding: 0.15rem 0.5rem;
            font-size: 0.82rem;
            font-weight: 500;
            margin-right: 0.35rem;
            margin-top: 0.45rem;
        }
        .sp-tag-match {
            background-color: #FFFFFF;
            border-color: #164E63;
            color: #164E63;
            font-weight: 600;
        }
        .sp-tag-target {
            border-color: #92400E;
            color: #92400E;
            background-color: #FFFFFF;
            font-weight: 600;
        }
        .sp-alert-error {
            background-color: #FEF2F2;
            border: 1px solid #7F1D1D;
            border-left: 4px solid #7F1D1D;
            color: #7F1D1D;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }
        .sp-alert-info {
            background-color: #FFFFFF;
            border: 1px solid #164E63;
            border-left: 4px solid #164E63;
            color: #182026;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }
        .stButton > button, .stDownloadButton > button {
            min-height: 44px;
            border-radius: 4px;
            font-weight: 600;
            cursor: pointer;
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 2px solid #164E63;
            outline-offset: 2px;
        }
        div[data-baseweb="tab-list"] button {
            min-height: 44px;
            font-weight: 500;
        }
        @media (max-width: 640px) {
            .sp-step-metrics {
                text-align: left;
                width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# [ALUR DEMO - STEP 1] Memuat bundle model ML dan katalog kursus Coursera ke cache Streamlit.
@st.cache_resource
def load_predictor() -> CareerPredictor:
    return CareerPredictor(
        raw_csv_path=RAW_CAREER_CSV,
        processed_dir=DATA_PROCESSED_DIR,
    )


@st.cache_resource
def load_recommender() -> CourseRecommender:
    return CourseRecommender(
        raw_coursera_csv=RAW_COURSERA_CSV,
        processed_dir=DATA_PROCESSED_DIR,
    )


def _init_session_state() -> None:
    if "has_predicted" not in st.session_state:
        st.session_state.has_predicted = False
    if "preset_choice" not in st.session_state:
        st.session_state.preset_choice = "Kustom (Pilih Manual)"
    if "input_age" not in st.session_state:
        st.session_state.input_age = 26
    if "input_education" not in st.session_state:
        st.session_state.input_education = "Bachelor's"
    if "input_skills" not in st.session_state:
        st.session_state.input_skills = []
    if "input_interests" not in st.session_state:
        st.session_state.input_interests = []


def _apply_preset(preset_name: str) -> None:
    preset = ui_copy.PRESET_PROFILES.get(preset_name)
    if preset is None:
        return
    st.session_state.preset_choice = preset_name
    st.session_state.input_age = int(preset["age"])
    st.session_state.input_education = str(preset["education"])
    st.session_state.input_skills = list(preset["skills"])
    st.session_state.input_interests = list(preset["interests"])


def _on_preset_change() -> None:
    preset_name = st.session_state.preset_choice
    if preset_name != "Kustom (Pilih Manual)":
        _apply_preset(preset_name)


# [FITUR 10 - Ekspor Laporan Markdown & CSV] Menyusun ringkasan prediksi karir dan kursus ke Markdown/CSV.
def _format_markdown_report(
    age: int,
    education: str,
    user_skills: List[str],
    user_interests: List[str],
    prediction: PredictionResult,
    courses: List[RecommendedCourse],
) -> str:
    top_fam = prediction.top_families[0]
    lines = [
        f"# Laporan Prediksi Karir SkillPath: {prediction.top_specific_role}",
        "",
        f"- **Model Klasifikasi:** {prediction.model_name}",
        f"- **Domain Karir Teratas:** {top_fam.family} ({top_fam.probability * 100:.1f}%)",
        f"- **Profesi Spesifik Disarankan:** {prediction.top_specific_role} (skor {prediction.top_specific_role_score:.3f})",
        f"- **Profil Input:** Usia {age} tahun | Pendidikan {education}",
        f"- **Keahlian Anda:** {', '.join(user_skills) if user_skills else '-'}",
        f"- **Minat Anda:** {', '.join(user_interests) if user_interests else '-'}",
        f"- **Skill Cocok:** {', '.join(prediction.matched_skills) if prediction.matched_skills else '-'}",
        f"- **Skill Gap Utama:** {', '.join(prediction.gap_skills) if prediction.gap_skills else '-'}",
        "",
        "## Top-3 Domain Karir",
        "",
    ]
    for rank, fam in enumerate(prediction.top_families, start=1):
        lines.append(f"{rank}. **{fam.family}** — {fam.probability * 100:.1f}%")
    lines.extend(["", "## Rekomendasi Kursus Coursera Pelengkap", ""])
    if courses:
        for idx, c in enumerate(courses, start=1):
            lines.append(
                f"{idx}. **{c.name}** ({c.university}) — {c.difficulty} | Rating {c.rating:.1f} | "
                f"{c.estimated_hours} jam | {c.access_tier} | Relevansi TF-IDF: {c.relevance_score:.3f} | "
                f"[Tautan]({c.url})"
            )
    else:
        lines.append("_Tidak ada kursus yang lolos filter aktif._")
    return "\n".join(lines)


def _format_courses_csv(courses: List[RecommendedCourse]) -> str:
    rows = [
        {
            "Peringkat": idx,
            "Kursus": c.name,
            "Universitas": c.university,
            "Kesulitan": c.difficulty,
            "Rating": c.rating,
            "Akses": c.access_tier,
            "Estimasi_Jam": c.estimated_hours,
            "Indeks_Biaya": c.cost_index,
            "Relevansi_TFIDF": c.relevance_score,
            "Gap_Skill_Cocok": "; ".join(c.matched_gap_skills),
            "URL": c.url,
        }
        for idx, c in enumerate(courses, start=1)
    ]
    buf = StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


# [FITUR 1 - Empty State & Ringkasan Dataset] Menampilkan panduan awal dan cakupan 8 domain karir sebelum prediksi.
def _render_empty_state(predictor: CareerPredictor, recommender: CourseRecommender) -> None:
    st.markdown(
        f"""
        <div class="sp-alert-info">
            <h3 style="margin-top:0; margin-bottom:0.4rem;">{ui_copy.EMPTY_STATE_TITLE}</h3>
            <p style="margin-bottom:0;">{ui_copy.EMPTY_STATE_BODY}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Cakupan 8 Domain Karir & Dataset Pelatihan")
    rows = []
    for family, prof in predictor.family_profiles.items():
        rows.append(
            {
                "Domain Karir": family,
                "Jumlah Profil Bersih": prof["count"],
                "Contoh Profesi Spesifik": ", ".join(prof["roles"][:3]),
                "Skill Dominan": ", ".join(prof["skills"][:4]),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    rep = predictor.audit_report
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "100 Data Latih Valid (Clean Dataset)",
        f"{rep.clean_rows}",
        f"dari {rep.raw_rows} baris mentah",
        help="100 baris konsisten (CandidateID 1-100) dengan 61 profil unik dan 0 konflik label.",
    )
    c2.metric(
        "Domain Karir",
        f"{rep.num_career_families}",
        f"{rep.num_specific_roles} profesi spesifik",
        help="32 profesi spesifik dikelompokkan ke 8 domain karir agar klasifikasi seimbang.",
    )
    c3.metric(
        "Kursus Coursera Terkurasi",
        f"{len(recommender.catalog)}",
        help="Disaring dari 3.522 kursus mentah Kaggle berdasarkan rating >= 4.0 dan relevansi TF-IDF.",
    )
    with st.expander("Lihat Penjelasan: Sumber Data & Audit Kualitas", expanded=False):
        st.write(ui_copy.EXPLAIN_EMPTY_DATASET)


# [FITUR 7 - Rekomendasi Kursus Coursera] Menampilkan kartu kursus pelengkap penutup skill gap.
def _render_course_cards(courses: List[RecommendedCourse]) -> None:
    for idx, c in enumerate(courses, start=1):
        idx_cls = "sp-step-idx sp-step-idx-accent" if idx == 1 else "sp-step-idx"
        gap_tags = "".join(
            f'<span class="sp-tag sp-tag-target">Menutup gap: {g}</span>'
            for g in c.matched_gap_skills
        )
        if not gap_tags:
            gap_tags = '<span class="sp-tag">Relevan untuk profesi target</span>'
        st.markdown(
            f"""
            <div class="sp-step-row">
                <div class="sp-step-top">
                    <div class="sp-step-left">
                        <span class="{idx_cls}">{idx:02d}</span>
                        <div>
                            <p class="sp-step-title">{c.name}</p>
                            <div class="sp-step-meta">
                                {c.university} &middot; {c.difficulty} &middot; Rating {c.rating:.1f} &middot; {c.access_tier}
                            </div>
                            <div>{gap_tags}</div>
                        </div>
                    </div>
                    <div class="sp-step-metrics">
                        <div><strong>{c.estimated_hours} jam</strong> | Biaya: {c.cost_index}</div>
                        <div style="color:#4A5560;">TF-IDF: {c.relevance_score:.3f}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Detail kursus {idx:02d}: {c.name[:55]}"):
            st.write(f"**Ringkasan silabus:** {c.description}...")
            if c.skills_raw:
                st.write(f"**Tag keahlian sumber:** {c.skills_raw}")
            if c.url:
                st.write(f"**Tautan resmi Coursera:** [{c.url}]({c.url})")


# [ALUR DEMO - STEP 2] Alur utama aplikasi Streamlit: sidebar input, inferensi ML, rekomendasi kursus, dan 3 tab hasil.
def main() -> None:
    _inject_design_styles()
    predictor = load_predictor()
    recommender = load_recommender()
    _init_session_state()

    st.markdown(
        f"""
        <div class="sp-header">
            <div class="sp-kicker">Sistem Cerdas &middot; Supervised Machine Learning</div>
            <h1 style="margin:0;">{ui_copy.APP_TITLE}</h1>
            <p class="sp-subtitle">{ui_copy.APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header(ui_copy.NAV_CONTROLS_TITLE)
        # [FITUR 2 - Profil Cepat (Preset)] Mengisi otomatis usia, pendidikan, skill, dan minat dari preset.
        st.selectbox(
            ui_copy.LABEL_PRESET_PROFILE,
            options=list(ui_copy.PRESET_PROFILES.keys()),
            key="preset_choice",
            on_change=_on_preset_change,
            help=ui_copy.HELP_PRESET_PROFILE,
        )
        # [FITUR 3 - Input Profil & Parameter Model] Input usia, pendidikan, keahlian, minat, serta pilihan model & filter kursus.
        age = st.slider(
            ui_copy.LABEL_AGE,
            min_value=18,
            max_value=55,
            key="input_age",
            help=ui_copy.HELP_AGE,
        )
        education = st.selectbox(
            ui_copy.LABEL_EDUCATION,
            options=predictor.education_levels,
            key="input_education",
            help=ui_copy.HELP_EDUCATION,
        )
        skills = st.multiselect(
            ui_copy.LABEL_SKILLS,
            options=predictor.available_skills,
            key="input_skills",
            help=ui_copy.HELP_SKILLS,
        )
        interests = st.multiselect(
            ui_copy.LABEL_INTERESTS,
            options=predictor.available_interests,
            key="input_interests",
            help=ui_copy.HELP_INTERESTS,
        )

        st.divider()
        model_keys = list(ui_copy.MODEL_LABELS.keys())
        selected_model_key = st.selectbox(
            ui_copy.LABEL_MODEL_CHOICE,
            options=model_keys,
            index=0,
            format_func=lambda k: ui_copy.MODEL_LABELS[k],
            help=ui_copy.HELP_MODEL_CHOICE,
        )
        free_only = st.checkbox(ui_copy.LABEL_FREE_ONLY, value=False)
        max_course_hours = st.slider(
            ui_copy.LABEL_MAX_COURSE_HOURS,
            min_value=6,
            max_value=38,
            value=38,
            step=1,
            help=ui_copy.HELP_MAX_COURSE_HOURS,
        )

        run_clicked = st.button(ui_copy.CTA_RUN_PREDICT, type="primary", use_container_width=True)
        reset_clicked = st.button(ui_copy.CTA_RESET, use_container_width=True)

        if reset_clicked:
            st.session_state.has_predicted = False
            st.rerun()
        if run_clicked:
            st.session_state.has_predicted = True

    if not st.session_state.has_predicted:
        _render_empty_state(predictor, recommender)
        if st.button(ui_copy.CTA_EXAMPLE, type="primary"):
            if not st.session_state.input_skills and not st.session_state.input_interests:
                _apply_preset(ui_copy.DEFAULT_PRESET_KEY)
            st.session_state.has_predicted = True
            st.rerun()
        return

    # [ALUR DEMO - STEP 3] Menjalankan inferensi model ML terpilih pada profil pengguna.
    with st.spinner(ui_copy.LOADING_MESSAGE):
        prediction = predictor.predict(
            age=age,
            education=education,
            skills=skills,
            interests=interests,
            model_key=selected_model_key,
            top_k_families=3,
        )

    if prediction.warning_message:
        st.markdown(
            f"""
            <div class="sp-alert-error">
                <h3 style="margin-top:0; margin-bottom:0.4rem; color:#7F1D1D;">{ui_copy.EMPTY_INPUT_TITLE}</h3>
                <p style="margin-bottom:0;">{prediction.warning_message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # [ALUR DEMO - STEP 4] Mencocokkan skill gap ke katalog Coursera menggunakan TF-IDF cosine similarity.
    top_fam = prediction.top_families[0]
    courses = recommender.recommend(
        predicted_family=top_fam.family,
        predicted_role=prediction.top_specific_role,
        gap_skills=prediction.gap_skills,
        user_skills=skills,
        free_only=free_only,
        max_course_hours=None if max_course_hours >= 38 else max_course_hours,
        top_n=6,
    )
    prediction.recommended_courses = courses
    active_bm = predictor.benchmarks[selected_model_key]

    # [FITUR 4 - Ringkasan KPI Prediksi] Menampilkan 4 metrik utama hasil klasifikasi dan kesiapan skill.
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Domain Karir Teratas",
        top_fam.family,
        f"{top_fam.probability * 100:.1f}% keyakinan",
        help="Tingkat Keyakinan Prediksi (Probabilitas) model terhadap domain karir teratas.",
    )
    m2.metric(
        "Profesi Spesifik Disarankan",
        prediction.top_specific_role,
        help="Sub-profesi terbaik berdasarkan gabungan probabilitas Random Forest dan kecocokan profil.",
    )
    m3.metric(
        "Kesiapan Skill",
        f"{len(prediction.matched_skills)} cocok",
        f"{len(prediction.gap_skills)} kesenjangan (gap)",
        help="Jumlah keahlian yang sudah cocok vs Kesenjangan Keahlian (Skill Gap) untuk dipelajari.",
    )
    m4.metric(
        "Model Aktif",
        active_bm.model_name,
        f"CV Acc {active_bm.stratified_accuracy * 100:.1f}%",
        help="Akurasi Validasi Silang Seimbang (Stratified 5-Fold CV) pada 100 Data Latih Valid.",
    )

    tab1, tab2, tab3 = st.tabs(ui_copy.TAB_LABELS)

    with tab1:
        # [FITUR 5 - Top-3 Domain Karir & Peringkat Profesi Spesifik] Visualisasi probabilitas domain dan sub-role.
        st.subheader("Top-3 Tingkat Keyakinan Prediksi (Probabilitas Domain Karir)")
        prob_df = pd.DataFrame(
            [
                {
                    "Domain Karir": f.family,
                    "Probabilitas (%)": round(f.probability * 100.0, 2),
                    "Kategori": "Utama" if i == 0 else "Alternatif",
                }
                for i, f in enumerate(prediction.top_families)
            ]
        )
        prob_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Domain Karir:N", sort="-x", title=None),
                x=alt.X("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100]), title="Tingkat Keyakinan (%)"),
                color=alt.Color(
                    "Kategori:N",
                    scale=alt.Scale(domain=["Utama", "Alternatif"], range=["#164E63", "#94A3B8"]),
                    legend=None,
                ),
                tooltip=["Domain Karir", "Probabilitas (%)"],
            )
            .properties(height=180)
        )
        st.altair_chart(prob_chart, use_container_width=True)

        st.subheader(f"Peringkat Profesi Spesifik di {top_fam.family}")
        sub_df = pd.DataFrame(
            [
                {"Profesi Spesifik": role, "Skor Gabungan (RF + Kecocokan Skill)": score}
                for role, score in top_fam.specific_roles
            ]
        )
        st.dataframe(sub_df, use_container_width=True, hide_index=True)

        # [FITUR 6 - Analisis Kecocokan & Kesenjangan Skill] Menampilkan skill cocok dan skill gap utama.
        st.subheader("Analisis Kecocokan & Kesenjangan Keahlian (Skill Gap)")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Keahlian yang sudah sesuai:**")
            if prediction.matched_skills:
                st.markdown(
                    "".join(f'<span class="sp-tag sp-tag-match">{s}</span>' for s in prediction.matched_skills),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Belum ada kecocokan langsung dengan keahlian inti profesi teratas.")
        with col_s2:
            st.markdown("**Kesenjangan Keahlian (Skill Gap) untuk dipelajari:**")
            if prediction.gap_skills:
                st.markdown(
                    "".join(f'<span class="sp-tag sp-tag-target">+ {s}</span>' for s in prediction.gap_skills),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Seluruh keahlian inti profesi teratas sudah Anda kuasai.")

        st.divider()
        st.subheader("Rekomendasi Kursus Coursera Pelengkap")
        if courses:
            _render_course_cards(courses)
        else:
            st.markdown(
                f"""
                <div class="sp-alert-error">
                    <h4 style="margin-top:0; margin-bottom:0.35rem; color:#7F1D1D;">{ui_copy.NO_COURSES_TITLE}</h4>
                    <p style="margin-bottom:0;">{ui_copy.NO_COURSES_SUGGESTION}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Lihat Penjelasan: Cara Menghitung Skor Kemiripan Materi (TF-IDF & Cosine Similarity)", expanded=False):
            st.write(
                f"Kursus diperingkatkan menggunakan Skor Kemiripan Materi (TF-IDF & Cosine Similarity) "
                f"terhadap profesi '{prediction.top_specific_role}' dan Kesenjangan Keahlian (Skill Gap) Anda, "
                f"ditambah bonus kecil kesesuaian domain dan rating. "
                f"Filter aktif saat ini: Gratis saja = {'Ya' if free_only else 'Tidak'}, maks durasi = {max_course_hours} jam."
            )

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "Unduh Laporan Karir (.md)",
                data=_format_markdown_report(age, education, skills, interests, prediction, courses),
                file_name=f"skillpath_karir_{selected_model_key}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "Unduh Rekomendasi Kursus (.csv)",
                data=_format_courses_csv(courses),
                file_name=f"skillpath_kursus_{selected_model_key}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with tab2:
        # [FITUR 8 - Interpretabilitas & Feature Importance] Menjelaskan bobot fitur aktif, fitur global, dan aturan Decision Tree.
        st.subheader(f"Faktor Penentu Prediksi (Feature Importance): {top_fam.family}")
        if prediction.explanation_features:
            exp_df = pd.DataFrame(
                [{"Fitur Profil Aktif": k, "Importance": v} for k, v in prediction.explanation_features]
            )
            exp_chart = (
                alt.Chart(exp_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#B45309")
                .encode(
                    y=alt.Y("Fitur Profil Aktif:N", sort="-x", title=None),
                    x=alt.X("Importance:Q", title="Skor Kepentingan Fitur"),
                    tooltip=["Fitur Profil Aktif", "Importance"],
                )
                .properties(height=max(200, len(exp_df) * 28))
            )
            st.altair_chart(exp_chart, use_container_width=True)
        else:
            st.info("Tidak ada fitur biner profil aktif yang berkontribusi positif pada model ini.")

        st.subheader(f"Top-15 Faktor Penentu Global ({active_bm.model_name})")
        glob_df = pd.DataFrame(
            [{"Fitur": k, "Importance": v} for k, v in active_bm.top_features[:15]]
        )
        glob_chart = (
            alt.Chart(glob_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#164E63")
            .encode(
                y=alt.Y("Fitur:N", sort="-x", title=None),
                x=alt.X("Importance:Q", title="Skor Kepentingan Global"),
                tooltip=["Fitur", "Importance"],
            )
            .properties(height=360)
        )
        st.altair_chart(glob_chart, use_container_width=True)

        with st.expander("Lihat Penjelasan: Cara Membaca Faktor Penentu Prediksi (Feature Importance)", expanded=False):
            st.write(
                "Grafik atas menampilkan bobot kontribusi fitur yang aktif pada profil Anda saat ini, "
                "sedangkan grafik bawah menampilkan 15 fitur paling berpengaruh secara keseluruhan pada model terpilih."
            )

        with st.expander("Inspeksi Aturan Keputusan Decision Tree (Kedalaman Maks. 4)", expanded=False):
            st.code(predictor.tree_rules_text, language="text")

    with tab3:
        # [FITUR 9 - Benchmark & Audit Dataset] Menampilkan perbandingan 3 model, Confusion Matrix, dan audit data Kaggle.
        st.subheader("Perbandingan Performa: Decision Tree vs Random Forest vs Gradient Boosting")
        bench_rows = []
        raw_clean_rows = []
        cv_long_rows = []
        for bm in predictor.benchmarks.values():
            bench_rows.append(
                {
                    "Model": bm.model_name,
                    "Validasi Silang Seimbang (Stratified 5-Fold)": f"{bm.stratified_accuracy:.3f} (±{bm.stratified_accuracy_std:.3f})",
                    "Precision (Macro)": bm.stratified_precision_macro,
                    "Recall (Macro)": bm.stratified_recall_macro,
                    "Keseimbangan Akurasi (Macro F1)": bm.stratified_f1_macro,
                    "F1 (Weighted)": bm.stratified_f1_weighted,
                    "Validasi Anti-Duplikat (Grouped 5-Fold)": bm.grouped_accuracy,
                    "Grouped F1 (Macro)": bm.grouped_f1_macro,
                    "Raw 200 Acc": bm.raw_200_stratified_accuracy,
                    "Train (ms)": bm.train_time_ms,
                    "Predict (ms)": bm.predict_time_ms,
                }
            )
            cv_long_rows.append({"Model": bm.model_name, "Skema CV": "Stratified 5-Fold", "Akurasi": bm.stratified_accuracy})
            cv_long_rows.append({"Model": bm.model_name, "Skema CV": "Grouped 5-Fold (Anti-Duplikat)", "Akurasi": bm.grouped_accuracy})
            raw_clean_rows.append({"Model": bm.model_name, "Dataset": "Raw Kaggle (200 baris)", "Akurasi": bm.raw_200_stratified_accuracy})
            raw_clean_rows.append({"Model": bm.model_name, "Dataset": "100 Data Latih Valid", "Akurasi": bm.stratified_accuracy})

        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            cv_chart = (
                alt.Chart(pd.DataFrame(cv_long_rows))
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Skema CV:N",
                    y=alt.Y("Akurasi:Q", scale=alt.Scale(domain=[0, 1]), title="Akurasi"),
                    color=alt.Color(
                        "Skema CV:N",
                        scale=alt.Scale(
                            domain=["Stratified 5-Fold", "Grouped 5-Fold (Anti-Duplikat)"],
                            range=["#164E63", "#B45309"],
                        ),
                    ),
                    tooltip=["Model", "Skema CV", "Akurasi"],
                )
                .properties(title="Stratified vs Grouped Cross-Validation", height=270)
            )
            st.altair_chart(cv_chart, use_container_width=True)

        with c_chart2:
            rc_chart = (
                alt.Chart(pd.DataFrame(raw_clean_rows))
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Dataset:N",
                    y=alt.Y("Akurasi:Q", scale=alt.Scale(domain=[0, 1]), title="Akurasi Stratified 5-Fold"),
                    color=alt.Color(
                        "Dataset:N",
                        scale=alt.Scale(
                            domain=["Raw Kaggle (200 baris)", "100 Data Latih Valid"],
                            range=["#94A3B8", "#164E63"],
                        ),
                    ),
                    tooltip=["Model", "Dataset", "Akurasi"],
                )
                .properties(title="Dampak Pembersihan Data (Raw vs Clean)", height=270)
            )
            st.altair_chart(rc_chart, use_container_width=True)

        with st.expander("Lihat Penjelasan: Mengapa Akurasi Stratified (90,0%) Berbeda dengan Grouped (71,0%)?", expanded=False):
            st.write(
                "Dari 100 Data Latih Valid, terdapat 61 kombinasi profil (Skills, Interests) unik sehingga beberapa profil berulang. "
                "Validasi Silang Seimbang (Stratified 5-Fold CV) mengizinkan profil identik muncul di data latih dan uji, "
                "sedangkan Validasi Anti-Duplikat (Grouped 5-Fold CV) memisahkan seluruh profil identik antar-fold "
                "untuk menguji generalisasi ke kombinasi profil yang benar-benar baru."
            )

        st.subheader("Peta Ketepatan Klasifikasi (Confusion Matrix - Stratified 5-Fold)")
        cm_keys = list(ui_copy.MODEL_LABELS.keys())
        cm_default_idx = cm_keys.index(selected_model_key)
        cm_model_key = st.selectbox(
            "Pilih model untuk Confusion Matrix",
            options=cm_keys,
            index=cm_default_idx,
            format_func=lambda k: ui_copy.MODEL_LABELS[k],
            key="cm_model_selector",
        )
        cm_bm = predictor.benchmarks[cm_model_key]
        cm_rows = []
        for i, true_lbl in enumerate(cm_bm.class_labels):
            for j, pred_lbl in enumerate(cm_bm.class_labels):
                cm_rows.append(
                    {
                        "Aktual": true_lbl,
                        "Prediksi": pred_lbl,
                        "Jumlah": cm_bm.confusion_matrix[i][j],
                    }
                )
        cm_df = pd.DataFrame(cm_rows)
        base_cm = alt.Chart(cm_df).encode(
            x=alt.X("Prediksi:N", title="Domain Prediksi", axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("Aktual:N", title="Domain Aktual"),
        )
        heatmap = base_cm.mark_rect().encode(
            color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="tealblues")),
            tooltip=["Aktual", "Prediksi", "Jumlah"],
        )
        text_cm = base_cm.mark_text(fontSize=11, fontWeight="bold").encode(
            text="Jumlah:Q",
            color=alt.condition(alt.datum.Jumlah >= 5, alt.value("#FFFFFF"), alt.value("#182026")),
        )
        st.altair_chart((heatmap + text_cm).properties(height=360), use_container_width=True)

        st.subheader("Ringkasan Audit Kualitas Dataset Kaggle")
        rep = predictor.audit_report
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Baris Mentah", f"{rep.raw_rows}")
        a2.metric("Anomali Dibuang", f"{rep.dropped_anomalous_rows}", "ID 101-200")
        a3.metric("Konflik Label Mentah", f"{rep.raw_conflict_groups}", f"Menjadi {rep.clean_conflict_groups}")
        a4.metric("Akurasi RF di Blok Anomali", f"{rep.noisy_half_accuracy_from_clean_rf * 100:.1f}%")
        with st.expander("Lihat Penjelasan: Mengapa Baris CandidateID 101-200 Dibuang?", expanded=False):
            st.write(
                f"Pada dataset mentah career_recommendation.csv ({rep.raw_rows} baris), "
                f"baris CandidateID 101-200 ditemukan berupa pola sintetis siklik yang mengalami label corruption "
                f"(20 kelompok (Skills, Interests) memiliki label profesi saling bertentangan). "
                f"Random Forest yang dilatih pada 100 Data Latih Valid hanya memperoleh akurasi "
                f"{rep.noisy_half_accuracy_from_clean_rf * 100:.1f}% pada blok 101-200. "
                f"Setelah pembersihan, {rep.clean_rows} Data Latih Valid ({rep.unique_profiles} profil unik, "
                f"0 konflik label) digunakan untuk pelatihan akhir."
            )


if __name__ == "__main__":
    main()
