from io import StringIO
import math
from pathlib import Path
from typing import Dict, List, Set

import altair as alt
import pandas as pd
import streamlit as st

from core.graph_builder import KnowledgeBase
from core.heuristics import OPTIMIZATION_MODES
from core.models import SearchResult
from core.search_engine import run_beam_search, run_best_first_search, run_bfs
from core import ui_copy


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "processed"

st.set_page_config(
    page_title="SkillPath | State-Space Curriculum Search",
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


# Menyimpan objek KnowledgeBase di cache agar JSON tidak dibaca ulang setiap kali slider digeser.
@st.cache_resource
def load_kb() -> KnowledgeBase:
    return KnowledgeBase(DATA_DIR)


def _init_session_state(kb: KnowledgeBase) -> None:
    if "has_searched" not in st.session_state:
        st.session_state.has_searched = False
    if "selected_initial_skills" not in st.session_state:
        st.session_state.selected_initial_skills = []
    if "preset_choice" not in st.session_state:
        st.session_state.preset_choice = "Kustom (Pilih Manual)"


def _on_preset_change() -> None:
    preset_name = st.session_state.preset_choice
    if preset_name != "Kustom (Pilih Manual)":
        st.session_state.selected_initial_skills = list(
            ui_copy.PRESET_PROFILES.get(preset_name, [])
        )


# Menyusun teks rencana belajar dalam format Markdown untuk fitur unduh.
def _format_markdown_plan(
    role_name: str,
    mode_label: str,
    hours_per_week: int,
    res: SearchResult,
    kb: KnowledgeBase,
) -> str:
    lines = [
        f"# Rencana Belajar SkillPath: {role_name}",
        "",
        f"- **Metode:** {res.algorithm}",
        f"- **Mode Optimasi:** {mode_label}",
        f"- **Total Modul:** {len(res.steps)}",
        f"- **Total Estimasi Jam:** {res.total_hours} jam (sekitar {math.ceil(res.total_hours / max(1, hours_per_week))} minggu @ {hours_per_week} jam/minggu)",
        f"- **Total Indeks Biaya:** {res.total_cost_index}",
        "",
        "## Urutan Modul",
        "",
    ]
    for step in res.steps:
        gained = ", ".join(kb.skills[sid].name for sid in step.newly_acquired if sid in kb.skills)
        lines.append(
            f"{step.step_number}. **{step.course.name}** ({step.course.university}) - "
            f"{step.course.estimated_hours} jam | {step.course.access_tier} | "
            f"Kompetensi baru: {gained} | [Tautan Kursus]({step.course.url})"
        )
    return "\n".join(lines)


# Menyusun tabel jadwal belajar dalam format CSV untuk fitur unduh.
def _format_csv_plan(res: SearchResult, kb: KnowledgeBase) -> str:
    rows = []
    for step in res.steps:
        gained = "; ".join(kb.skills[sid].name for sid in step.newly_acquired if sid in kb.skills)
        rows.append(
            {
                "Langkah": step.step_number,
                "Kursus": step.course.name,
                "Universitas": step.course.university,
                "Kesulitan": step.course.difficulty,
                "Akses": step.course.access_tier,
                "Estimasi_Jam": step.course.estimated_hours,
                "Biaya_Indeks": step.course.cost_index,
                "g_cost": step.g_cost,
                "h_cost": step.h_cost,
                "f_cost": step.f_cost,
                "Kompetensi_Diperoleh": gained,
                "URL": step.course.url,
            }
        )
    buf = StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


# Membuat kode DOT Graphviz untuk menggambar graf DAG prasyarat pada Tab 2.
def _build_dag_dot(
    kb: KnowledgeBase,
    initial_skills: Set[str],
    target_skills: Set[str],
    acquired_by_path: Set[str],
) -> str:
    cone: Set[str] = set(target_skills)
    queue = list(target_skills)
    while queue:
        sid = queue.pop(0)
        if sid in kb.skills:
            for pre in kb.skills[sid].prerequisites:
                if pre not in cone:
                    cone.add(pre)
                    queue.append(pre)

    dot_lines = [
        "digraph SkillDAG {",
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="IBM Plex Sans", fontsize=11, margin="0.16,0.08"];',
        '  edge [color="#4A5560", arrowsize=0.75];',
    ]
    for sid in sorted(cone):
        skill = kb.skills[sid]
        label = skill.name.replace('"', '\\"')
        if sid in initial_skills:
            fill = "#EFECE4"
            font = "#182026"
            border = "#4A5560"
            penwidth = "1.5"
        elif sid in acquired_by_path:
            fill = "#164E63"
            font = "#FFFFFF"
            border = "#B45309" if sid in target_skills else "#164E63"
            penwidth = "2.5" if sid in target_skills else "1.5"
        elif sid in target_skills:
            fill = "#FFFFFF"
            font = "#92400E"
            border = "#B45309"
            penwidth = "2.0"
        else:
            fill = "#FFFFFF"
            font = "#182026"
            border = "#D6D1C7"
            penwidth = "1.2"

        dot_lines.append(
            f'  "{sid}" [label="{label}", fillcolor="{fill}", fontcolor="{font}", color="{border}", penwidth={penwidth}];'
        )
        for pre in skill.prerequisites:
            if pre in cone:
                dot_lines.append(f'  "{pre}" -> "{sid}";')
    dot_lines.append("}")
    return "\n".join(dot_lines)


# Menampilkan layar awal (Empty State) sebelum pengguna menekan tombol pencarian.
def _render_empty_state(kb: KnowledgeBase) -> None:
    st.markdown(
        f"""
        <div class="sp-alert-info">
            <h3 style="margin-top:0; margin-bottom:0.4rem;">{ui_copy.EMPTY_STATE_TITLE}</h3>
            <p style="margin-bottom:0;">{ui_copy.EMPTY_STATE_BODY}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Cakupan Knowledge Base & Target Profesi Tersedia")
    role_rows = []
    for role in kb.role_list:
        target_names = ", ".join(kb.skills[s].name for s in role.target_skills[:4])
        role_rows.append(
            {
                "Target Profesi": role.name,
                "Lowongan Sumber (Kaggle)": role.job_count,
                "Kompetensi Inti": len(role.target_skills),
                "Contoh Skill Target": f"{target_names}, ...",
            }
        )
    st.dataframe(pd.DataFrame(role_rows), use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Keahlian Kanonik (DAG)", f"{len(kb.skill_list)}")
    c2.metric("Modul Coursera Terkurasi", f"{len(kb.courses)}")
    c3.metric("Lowongan Industri Sumber", "270")
    st.caption(ui_copy.DATA_SOURCE_NOTE)


# Menampilkan daftar modul berurutan beserta skor g(n), h(n), f(n), dan expander detail silabus.
def _render_step_cards(
    res: SearchResult, kb: KnowledgeBase, target_skills: Set[str], role_id: str
) -> None:
    for step in res.steps:
        c = step.course
        tags_html = []
        for sid in step.newly_acquired:
            sname = kb.skills[sid].name if sid in kb.skills else sid
            cls = "sp-tag sp-tag-target" if sid in target_skills else "sp-tag"
            tags_html.append(f'<span class="{cls}">+ {sname}</span>')

        rel_val = c.role_relevance.get(role_id, 0.0)
        st.markdown(
            f"""
            <div class="sp-step-row">
                <div class="sp-step-top">
                    <div class="sp-step-left">
                        <span class="sp-step-idx">{step.step_number:02d}</span>
                        <div>
                            <p class="sp-step-title">{c.name}</p>
                            <div class="sp-step-meta">
                                {c.university} &middot; {c.difficulty} &middot; Rating {c.rating:.1f} &middot; {c.access_tier}
                            </div>
                            <div>{''.join(tags_html)}</div>
                        </div>
                    </div>
                    <div class="sp-step-metrics">
                        <div><strong>{c.estimated_hours} jam</strong> | Biaya: {c.cost_index}</div>
                        <div style="color:#4A5560;">g={step.g_cost:.2f} | h={step.h_cost:.2f} | f={step.f_cost:.2f}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Detail & alasan pemilihan modul langkah {step.step_number:02d}"):
            pre_names = (
                ", ".join(kb.skills[p].name for p in c.pre_skills if p in kb.skills)
                if c.pre_skills
                else "Tidak ada prasyarat awal"
            )
            st.write(f"**Prasyarat terpenuhi:** {pre_names}")
            st.write(f"**Skor relevansi TF-IDF terhadap profesi:** {rel_val:.4f}")
            st.write(f"**Ringkasan silabus:** {c.description}...")
            st.write(f"**Tautan resmi Coursera:** [{c.url}]({c.url})")


# Alur utama aplikasi Streamlit: sidebar input, eksekusi 4 algoritma, penanganan error, dan 3 tab hasil.
def main() -> None:
    _inject_design_styles()
    kb = load_kb()
    _init_session_state(kb)

    st.markdown(
        f"""
        <div class="sp-header">
            <div class="sp-kicker">Sistem Cerdas &middot; State-Space Searching</div>
            <h1 style="margin:0;">{ui_copy.APP_TITLE}</h1>
            <p class="sp-subtitle">{ui_copy.APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    role_by_name: Dict[str, str] = {r.name: r.id for r in kb.role_list}
    skill_name_by_id: Dict[str, str] = {s.id: s.name for s in kb.skill_list}
    all_skill_ids = [s.id for s in kb.skill_list]

    with st.sidebar:
        st.header(ui_copy.NAV_CONTROLS_TITLE)
        selected_role_name = st.selectbox(
            ui_copy.LABEL_TARGET_ROLE,
            options=list(role_by_name.keys()),
            index=2,
        )
        selected_role_id = role_by_name[selected_role_name]
        role_obj = kb.roles[selected_role_id]

        st.selectbox(
            ui_copy.LABEL_PRESET_PROFILE,
            options=list(ui_copy.PRESET_PROFILES.keys()),
            key="preset_choice",
            on_change=_on_preset_change,
        )

        initial_selected = st.multiselect(
            ui_copy.LABEL_INITIAL_SKILLS,
            options=all_skill_ids,
            format_func=lambda sid: f"{skill_name_by_id[sid]} ({kb.skills[sid].category})",
            key="selected_initial_skills",
        )

        selected_mode = st.selectbox(
            ui_copy.LABEL_OPTIMIZATION_MODE,
            options=list(OPTIMIZATION_MODES),
            format_func=lambda m: ui_copy.MODE_LABELS[m],
        )

        hours_per_week = st.slider(
            ui_copy.LABEL_HOURS_PER_WEEK, min_value=2, max_value=40, value=10, step=1
        )
        free_only = st.checkbox(ui_copy.LABEL_FREE_ONLY, value=False)
        max_course_hours = st.slider(
            ui_copy.LABEL_MAX_COURSE_HOURS, min_value=8, max_value=38, value=38, step=1
        )
        beam_width = st.slider(
            ui_copy.LABEL_BEAM_WIDTH, min_value=2, max_value=15, value=5, step=1
        )

        run_clicked = st.button(ui_copy.CTA_RUN_SEARCH, type="primary", use_container_width=True)
        reset_clicked = st.button("Reset ke Kondisi Awal", use_container_width=True)

        if reset_clicked:
            st.session_state.has_searched = False
            st.rerun()

        if run_clicked:
            st.session_state.has_searched = True

    if not st.session_state.has_searched:
        _render_empty_state(kb)
        if st.button("Jalankan Pencarian Contoh Sekarang", type="primary"):
            st.session_state.has_searched = True
            st.rerun()
        return

    initial_skills = set(initial_selected)
    target_skills = set(role_obj.target_skills)
    filtered_courses = kb.filter_courses(
        free_only=free_only,
        max_course_hours=None if max_course_hours >= 38 else max_course_hours,
    )

    with st.spinner(ui_copy.LOADING_MESSAGE):
        astar_res = run_best_first_search(
            kb, initial_skills, target_skills, filtered_courses, selected_mode, selected_role_id, use_heuristic=True
        )
        dijkstra_res = run_best_first_search(
            kb, initial_skills, target_skills, filtered_courses, selected_mode, selected_role_id, use_heuristic=False
        )
        bfs_res = run_bfs(
            kb, initial_skills, target_skills, filtered_courses, selected_mode, selected_role_id
        )
        beam_res = run_beam_search(
            kb,
            initial_skills,
            target_skills,
            filtered_courses,
            selected_mode,
            selected_role_id,
            beam_width=beam_width,
        )

        # Compute 3 alternative optimization strategies under active filters.
        alt_results: Dict[str, SearchResult] = {}
        for mode_key in OPTIMIZATION_MODES:
            if mode_key == selected_mode:
                alt_results[mode_key] = astar_res
            else:
                alt_results[mode_key] = run_best_first_search(
                    kb, initial_skills, target_skills, filtered_courses, mode_key, selected_role_id, use_heuristic=True
                )

    if astar_res.already_satisfied:
        st.markdown(
            f"""
            <div class="sp-alert-info">
                <h3 style="margin-top:0; margin-bottom:0.4rem;">{ui_copy.ALREADY_SATISFIED_TITLE}</h3>
                <p style="margin-bottom:0;">{ui_copy.ALREADY_SATISFIED_BODY}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if not astar_res.found:
        blocker_names = [
            skill_name_by_id.get(sid, sid) for sid in astar_res.bottleneck_skills
        ]
        st.markdown(
            f"""
            <div class="sp-alert-error">
                <h3 style="margin-top:0; margin-bottom:0.4rem; color:#7F1D1D;">{ui_copy.INFEASIBLE_TITLE}</h3>
                <p style="margin-bottom:0.5rem;">
                    Tersedia <strong>{len(filtered_courses)}</strong> modul setelah filter aktif
                    (Gratis saja: {'Ya' if free_only else 'Tidak'}, maks durasi modul: {max_course_hours} jam).
                    Kompetensi penghambat (<em>bottleneck skills</em>) yang gagal dijangkau:
                    <strong>{', '.join(blocker_names) if blocker_names else 'Tidak teridentifikasi'}</strong>.
                </p>
                <p style="margin-bottom:0;">{ui_copy.INFEASIBLE_SUGGESTION}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    est_weeks = math.ceil(astar_res.total_hours / max(1, hours_per_week))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Modul Optimal", f"{len(astar_res.steps)} modul")
    m2.metric("Total Estimasi Durasi", f"{astar_res.total_hours} jam", f"~{est_weeks} minggu")
    m3.metric("Total Indeks Biaya", f"{astar_res.total_cost_index}")
    m4.metric(
        "Node Diekspansi (A*)",
        f"{astar_res.nodes_expanded} node",
        f"{astar_res.execution_time_ms:.2f} ms",
    )

    tab1, tab2, tab3 = st.tabs(ui_copy.TAB_LABELS)

    with tab1:
        st.subheader(f"Urutan Jalur Belajar Optimal: {role_obj.name}")
        st.caption(
            f"Mode aktif: {ui_copy.MODE_LABELS[selected_mode]} | "
            f"Modul lolos filter: {len(filtered_courses)} dari {len(kb.courses)} | "
            f"Skor relevansi rata-rata TF-IDF: {astar_res.avg_relevance:.4f}"
        )
        _render_step_cards(astar_res, kb, target_skills, selected_role_id)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "Unduh Rencana Belajar (.md)",
                data=_format_markdown_plan(
                    role_obj.name, ui_copy.MODE_LABELS[selected_mode], hours_per_week, astar_res, kb
                ),
                file_name=f"skillpath_{selected_role_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "Unduh Jadwal Detail (.csv)",
                data=_format_csv_plan(astar_res, kb),
                file_name=f"skillpath_{selected_role_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Perbandingan 3 Strategi Rute Alternatif (A* vs Beam Search)")
        alt_rows = []
        for mkey in OPTIMIZATION_MODES:
            r = alt_results[mkey]
            alt_rows.append(
                {
                    "Strategi Rute": ui_copy.MODE_LABELS[mkey],
                    "Jumlah Modul": len(r.steps) if r.found else 0,
                    "Total Jam": r.total_hours if r.found else 0,
                    "Estimasi Minggu": math.ceil(r.total_hours / max(1, hours_per_week)) if r.found else 0,
                    "Indeks Biaya": r.total_cost_index if r.found else 0,
                    "Relevansi Kerja": r.avg_relevance if r.found else 0.0,
                }
            )
        alt_rows.append(
            {
                "Strategi Rute": f"Alternatif Memori Terbatas ({beam_res.algorithm})",
                "Jumlah Modul": len(beam_res.steps) if beam_res.found else 0,
                "Total Jam": beam_res.total_hours if beam_res.found else 0,
                "Estimasi Minggu": math.ceil(beam_res.total_hours / max(1, hours_per_week)) if beam_res.found else 0,
                "Indeks Biaya": beam_res.total_cost_index if beam_res.found else 0,
                "Relevansi Kerja": beam_res.avg_relevance if beam_res.found else 0.0,
            }
        )
        st.dataframe(pd.DataFrame(alt_rows), use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Graf Ketergantungan Kompetensi (Skill Prerequisite DAG)")
        st.caption(
            "Biru teal: kompetensi diperoleh di jalur A* | Abu pasir: keahlian awal | "
            "Garis tepi cokelat: kompetensi target profesi."
        )
        acquired_skills: Set[str] = set()
        for s in astar_res.steps:
            acquired_skills.update(s.newly_acquired)

        dot_graph = _build_dag_dot(kb, initial_skills, target_skills, acquired_skills)
        st.graphviz_chart(dot_graph, use_container_width=True)

        st.subheader("Inspeksi Jejak Ekspansi State Space A*")
        if astar_res.trace:
            trace_df = pd.DataFrame(
                [
                    {
                        "Iterasi": t.iteration,
                        "Modul Aksi": t.action_course_name,
                        "g(n)": t.g_cost,
                        "h(n)": t.h_cost,
                        "f(n) = g + h": t.f_cost,
                        "Skill Dikuasai": t.skills_count,
                        "Sisa Skill Target": t.remaining_target_count,
                    }
                    for t in astar_res.trace
                ]
            )
            step_df = pd.DataFrame(
                [
                    {
                        "Langkah": s.step_number,
                        "g(n)": s.g_cost,
                        "h(n)": s.h_cost,
                        "f(n)": s.f_cost,
                    }
                    for s in astar_res.steps
                ]
            )
            if not step_df.empty:
                melted = step_df.melt(
                    id_vars=["Langkah"],
                    value_vars=["g(n)", "h(n)", "f(n)"],
                    var_name="Komponen",
                    value_name="Nilai",
                )
                line_chart = (
                    alt.Chart(melted)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Langkah:O", title="Langkah Jalur Terpilih"),
                        y=alt.Y("Nilai:Q", title="Skor Fungsi Evaluasi"),
                        color=alt.Color(
                            "Komponen:N",
                            scale=alt.Scale(
                                domain=["g(n)", "h(n)", "f(n)"],
                                range=["#164E63", "#B45309", "#182026"],
                            ),
                        ),
                        tooltip=["Langkah", "Komponen", "Nilai"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(line_chart, use_container_width=True)

            st.dataframe(trace_df.head(50), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Benchmark Langsung: BFS vs Dijkstra vs A* vs Beam Search")
        st.caption(
            "Seluruh angka di bawah diukur langsung pada konfigurasi input Anda saat ini."
        )
        bench_list: List[SearchResult] = [bfs_res, dijkstra_res, astar_res, beam_res]
        dijk_nodes = max(1, dijkstra_res.nodes_expanded)
        opt_cost = dijkstra_res.total_cost if dijkstra_res.found else 0.0

        bench_rows = []
        for res in bench_list:
            reduction_pct = (
                round((1.0 - res.nodes_expanded / dijk_nodes) * 100.0, 2)
                if dijkstra_res.found
                else 0.0
            )
            gap_pct = (
                round(((res.total_cost - opt_cost) / opt_cost) * 100.0, 2)
                if (res.found and opt_cost > 0)
                else None
            )
            bench_rows.append(
                {
                    "Algoritma": res.algorithm,
                    "Ditemukan": "Ya" if res.found else ("Dihentikan Batas Aman" if res.terminated_early else "Tidak"),
                    "Jumlah Modul": len(res.steps) if res.found else 0,
                    "Total Jam": res.total_hours if res.found else 0,
                    "Biaya Langkah g(n)": round(res.total_cost, 2) if res.found else None,
                    "Gap dari Optimal (%)": gap_pct,
                    "Nodes Expanded": res.nodes_expanded,
                    "Reduksi vs Dijkstra (%)": reduction_pct,
                    "Waktu (ms)": res.execution_time_ms,
                }
            )
        bench_df = pd.DataFrame(bench_rows)
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            node_chart = (
                alt.Chart(bench_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Algoritma:N", sort="-x", title=None),
                    x=alt.X("Nodes Expanded:Q", title="Jumlah Node Diekspansi"),
                    color=alt.condition(
                        alt.datum.Algoritma == "A* Search",
                        alt.value("#164E63"),
                        alt.value("#94A3B8"),
                    ),
                    tooltip=["Algoritma", "Nodes Expanded", "Waktu (ms)"],
                )
                .properties(title="Efisiensi Ruang Pencarian (Nodes Expanded)", height=240)
            )
            st.altair_chart(node_chart, use_container_width=True)

        with c_chart2:
            valid_cost_df = bench_df.dropna(subset=["Biaya Langkah g(n)"])
            cost_chart = (
                alt.Chart(valid_cost_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Algoritma:N", sort="x", title=None),
                    x=alt.X("Biaya Langkah g(n):Q", title="Total Biaya Langkah Optimal"),
                    color=alt.condition(
                        alt.datum.Algoritma == "A* Search",
                        alt.value("#B45309"),
                        alt.value("#64748B"),
                    ),
                    tooltip=["Algoritma", "Biaya Langkah g(n)", "Gap dari Optimal (%)"],
                )
                .properties(title="Kualitas Solusi (Biaya Langkah Total)", height=240)
            )
            st.altair_chart(cost_chart, use_container_width=True)


if __name__ == "__main__":
    main()
