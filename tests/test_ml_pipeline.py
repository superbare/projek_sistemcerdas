from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.course_recommender import CourseRecommender
from core.ml_pipeline import CAREER_FAMILIES, MODEL_SPECS, CareerPredictor


@pytest.fixture(scope="module")
def predictor() -> CareerPredictor:
    return CareerPredictor()


@pytest.fixture(scope="module")
def recommender() -> CourseRecommender:
    return CourseRecommender()


def test_dataset_audit_report(predictor: CareerPredictor) -> None:
    rep = predictor.audit_report
    assert rep.raw_rows == 200
    assert rep.clean_rows == 100
    assert rep.dropped_anomalous_rows == 100
    assert rep.raw_conflict_groups > 0
    assert rep.clean_conflict_groups == 0
    assert rep.num_career_families == len(CAREER_FAMILIES) == 8
    assert rep.num_specific_roles == 32
    assert rep.noisy_half_accuracy_from_clean_rf < 0.25


def test_all_tree_models_benchmarked_and_cleaning_improves_accuracy(
    predictor: CareerPredictor,
) -> None:
    assert set(predictor.benchmarks.keys()) == set(MODEL_SPECS.keys())
    for key, bm in predictor.benchmarks.items():
        cm_total = sum(sum(row) for row in bm.confusion_matrix)
        assert cm_total == 100, f"{key} confusion matrix sum mismatch: {cm_total}"
        assert len(bm.class_labels) == 8
        assert len(bm.top_features) > 0
        assert bm.stratified_accuracy >= 0.80
        assert bm.stratified_accuracy - bm.raw_200_stratified_accuracy >= 0.20
        assert bm.train_time_ms >= 0.0
        assert bm.predict_time_ms >= 0.0


def test_prediction_probability_invariants_and_realistic_profiles(
    predictor: CareerPredictor,
) -> None:
    cases = [
        (
            ["Python", "SQL", "Data Analysis", "Statistics"],
            ["Data Science", "Analytics"],
            {"Data & Analytics", "AI & Machine Learning"},
        ),
        (
            ["HTML", "CSS", "JavaScript", "React"],
            ["Web Development", "Software Development"],
            {"Software Development"},
        ),
        (
            ["Graphic Design", "UI/UX", "Adobe Creative Suite"],
            ["Arts", "Digital Media", "Design"],
            {"Design & UX"},
        ),
        (
            ["Digital Marketing", "SEO", "Content Creation", "Social Media"],
            ["Marketing", "Communications"],
            {"Marketing & Content"},
        ),
    ]
    for skills, interests, expected_families in cases:
        res = predictor.predict(
            age=25,
            education="Bachelor's",
            skills=skills,
            interests=interests,
            model_key="random_forest",
            top_k_families=len(CAREER_FAMILIES),
        )
        assert res.warning_message is None
        probs = [f.probability for f in res.top_families]
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert abs(sum(probs) - 1.0) < 0.02
        assert res.top_families[0].family in expected_families
        assert res.top_specific_role != ""


def test_empty_profile_returns_validation_warning(predictor: CareerPredictor) -> None:
    res = predictor.predict(
        age=24,
        education="Bachelor's",
        skills=[],
        interests=[],
        model_key="random_forest",
    )
    assert res.warning_message is not None
    assert res.top_families == []
    assert res.top_specific_role == ""


def test_course_recommender_filtering(recommender: CourseRecommender) -> None:
    assert len(recommender.catalog) >= 400

    base_courses = recommender.recommend(
        predicted_family="Data & Analytics",
        predicted_role="Data Analyst",
        gap_skills=["SQL", "Data Visualization", "Data Warehousing"],
        user_skills=["Python"],
        top_n=6,
    )
    assert len(base_courses) == 6
    assert all(c.rating >= 4.0 for c in base_courses)

    free_courses = recommender.recommend(
        predicted_family="Data & Analytics",
        predicted_role="Data Analyst",
        gap_skills=["SQL", "Data Visualization"],
        user_skills=["Python"],
        free_only=True,
        max_course_hours=20,
        top_n=6,
    )
    assert len(free_courses) >= 1
    assert all(c.cost_index == 0 and c.estimated_hours <= 20 for c in free_courses)

    impossible_courses = recommender.recommend(
        predicted_family="Data & Analytics",
        predicted_role="Data Analyst",
        gap_skills=["SQL"],
        user_skills=[],
        free_only=True,
        max_course_hours=5,
        top_n=6,
    )
    assert impossible_courses == []
