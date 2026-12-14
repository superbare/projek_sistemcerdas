from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Uji UI 1: memastikan halaman awal (Empty State) memuat 3 metrik dataset tanpa error.
def test_app_initial_empty_state_and_reset() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.metric) == 3
    # Verify initial knowledge base summary metrics match curated dataset counts.
    assert [m.value for m in at.metric] == ["31", "171", "270"]


# Uji UI 2: mengklik tombol pencarian lalu memastikan 4 metrik, 3 tab, dan 2 tombol unduh tampil.
def test_app_happy_path_search_and_tabs() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()

    # Click primary sidebar CTA 'Susun Jalur Belajar'.
    run_btn = next(b for b in at.sidebar.button if b.label == "Susun Jalur Belajar")
    run_btn.click().run()
    assert not at.exception

    # Verify 4 summary metrics and 3 tabs render with real search output.
    assert len(at.metric) == 4
    assert len(at.tabs) == 3
    assert len(at.expander) >= 1
    # Verify both download buttons exist in Tab 1 (no placebo controls).
    assert len(at.get("download_button")) == 2


# Uji UI 3: memastikan filter ekstrem memunculkan pesan bottleneck dan tombol Reset memulihkan layar awal.
def test_app_already_satisfied_and_infeasible_edge_cases() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()

    # Trigger infeasible constraint state: free_only=True + max_course_hours=8.
    at.sidebar.checkbox[0].check().run()
    at.sidebar.slider[1].set_value(8).run()
    run_btn = next(b for b in at.sidebar.button if b.label == "Susun Jalur Belajar")
    run_btn.click().run()
    assert not at.exception
    # No metrics strip shown on infeasible error state; error markdown renders instead.
    assert len(at.metric) == 0
    assert any("Jalur Tidak Ditemukan" in md.value for md in at.markdown)

    # Reset back to clean Empty State.
    reset_btn = next(b for b in at.sidebar.button if b.label == "Reset ke Kondisi Awal")
    reset_btn.click().run()
    assert not at.exception
    assert len(at.metric) == 3


# Uji UI 4: memastikan pesan konfirmasi tampil jika seluruh kompetensi target sudah dikuasai.
def test_app_already_satisfied_ui_state() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()

    # Select Data Analyst and fill all 9 target skills to verify the already-satisfied banner.
    at.sidebar.selectbox[0].select("Data Analyst").run()
    data_analyst_skills = [
        "spreadsheet_excel",
        "sql_basics",
        "relational_databases",
        "statistics_probability",
        "python_basics",
        "data_wrangling_pandas",
        "data_visualization",
        "bi_dashboards",
        "exploratory_data_analysis",
    ]
    at.sidebar.multiselect[0].set_value(data_analyst_skills).run()
    run_btn = next(b for b in at.sidebar.button if b.label == "Susun Jalur Belajar")
    run_btn.click().run()
    assert not at.exception
    assert any("Seluruh Kompetensi Inti Target Sudah Terpenuhi" in md.value for md in at.markdown)
