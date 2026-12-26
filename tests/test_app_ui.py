from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Uji UI 1: memastikan halaman awal (Empty State) memuat 3 metrik dataset tanpa error.
def test_app_initial_empty_state_and_reset() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.metric) == 3
    assert at.metric[0].value == "100"
    assert at.metric[1].value == "8"


def test_app_happy_path_prediction_and_tabs() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25)
    at.run()

    # Load preset profile and run ML prediction.
    at.sidebar.selectbox[0].select("Calon Data Scientist / Analyst").run()
    run_btn = next(b for b in at.sidebar.button if b.label == "Prediksi Karir & Rekomendasi")
    run_btn.click().run()
    assert not at.exception

    # 4 top KPI metrics + 4 dataset audit metrics inside Tab 3.
    assert len(at.metric) == 8
    assert len(at.tabs) == 3
    # 6 course expanders + 4 explanation/tree-rules expanders.
    assert len(at.expander) >= 10
    assert len(at.get("download_button")) == 2


def test_app_empty_profile_validation_state() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()

    # Submit default empty profile (0 skills, 0 interests).
    run_btn = next(b for b in at.sidebar.button if b.label == "Prediksi Karir & Rekomendasi")
    run_btn.click().run()
    assert not at.exception
    assert len(at.metric) == 0
    assert any("Profil Belum Lengkap" in md.value for md in at.markdown)


def test_app_strict_course_filter_edge_case() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25)
    at.run()

    at.sidebar.selectbox[0].select("Calon Software / Web Developer").run()
    at.sidebar.checkbox[0].check().run()
    at.sidebar.slider[1].set_value(6).run()
    run_btn = next(b for b in at.sidebar.button if b.label == "Prediksi Karir & Rekomendasi")
    run_btn.click().run()
    assert not at.exception
    # 4 top KPI metrics + 4 dataset audit metrics inside Tab 3.
    assert len(at.metric) == 8
    assert any("Tidak Ada Kursus Coursera" in md.value for md in at.markdown)

    reset_btn = next(b for b in at.sidebar.button if b.label == "Reset ke Kondisi Awal")
    reset_btn.click().run()
    assert not at.exception
    assert len(at.metric) == 3
