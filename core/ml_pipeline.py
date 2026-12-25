from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier, export_text

from core.ml_models import (
    CareerFamilyScore,
    DatasetAuditReport,
    ModelBenchmark,
    PredictionResult,
)


CAREER_FAMILIES: Dict[str, List[str]] = {
    "AI & Machine Learning": [
        "Machine Learning Engineer",
        "Deep Learning Engineer",
        "NLP Engineer",
        "AI Researcher",
        "AI Specialist",
    ],
    "Data & Analytics": [
        "Data Analyst",
        "Data Scientist",
        "Data Engineer",
    ],
    "Research & Science": [
        "Research Scientist",
        "Biostatistician",
        "Research Analyst",
    ],
    "Software Development": [
        "Software Developer",
        "Software Engineer",
        "Front-end Developer",
        "Backend Developer",
        "Full Stack Developer",
        "Mobile Developer",
    ],
    "Infrastructure, Security & Embedded": [
        "DevOps Engineer",
        "Cloud Engineer",
        "Cybersecurity Analyst",
        "Cybersecurity Specialist",
        "Embedded Systems Engineer",
        "Automation Engineer",
    ],
    "Design & UX": [
        "Graphic Designer",
        "UX Designer",
        "UX Researcher",
    ],
    "Marketing & Content": [
        "Digital Marketer",
        "Content Strategist",
        "Marketing Manager",
    ],
    "Business & Management": [
        "Project Manager",
        "Financial Analyst",
        "Business Analyst",
    ],
}

CAREER_TO_FAMILY: Dict[str, str] = {
    role: family for family, roles in CAREER_FAMILIES.items() for role in roles
}

EDUCATION_LEVELS: List[str] = ["Bachelor's", "Master's", "PhD"]

MODEL_SPECS: Dict[str, Tuple[str, object]] = {
    "decision_tree": (
        "Decision Tree",
        DecisionTreeClassifier(max_depth=10, random_state=42, class_weight="balanced"),
    ),
    "random_forest": (
        "Random Forest",
        RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
    ),
    "gradient_boosting": (
        "Gradient Boosting",
        GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.1, max_depth=3, random_state=42
        ),
    ),
}

# [SUMBER DATA] Lokasi default dataset mentah Kaggle, folder olahan, dan aset grafik.
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CAREER_CSV = ROOT_DIR / "data" / "raw" / "career_recommendation.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_ASSETS_DIR = ROOT_DIR / "docs" / "assets"


def parse_semicolon_list(val: str) -> List[str]:
    """Parse a semicolon-delimited string into a deduplicated ordered list."""
    if pd.isna(val):
        return []
    seen = set()
    items: List[str] = []
    for part in str(val).split(";"):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


# [METODE LEARNING - Feature Encoding] Mengubah Age, Education, Skills, dan Interests menjadi matriks numerik biner.
class CareerFeatureEncoder:
    """Encodes Age, Education, Skills, and Interests into a numeric matrix."""

    def __init__(self, education_levels: Optional[List[str]] = None):
        self.education_levels = list(education_levels or EDUCATION_LEVELS)
        self.skill_binarizer = MultiLabelBinarizer()
        self.interest_binarizer = MultiLabelBinarizer()
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "CareerFeatureEncoder":
        skills_col = df["Skills_List"] if "Skills_List" in df.columns else df["Skills"].map(parse_semicolon_list)
        interests_col = (
            df["Interests_List"] if "Interests_List" in df.columns else df["Interests"].map(parse_semicolon_list)
        )
        self.skill_binarizer.fit(skills_col.tolist())
        self.interest_binarizer.fit(interests_col.tolist())
        self.feature_names = (
            [f"Skill: {s}" for s in self.skill_binarizer.classes_]
            + [f"Interest: {i}" for i in self.interest_binarizer.classes_]
            + [f"Education: {e}" for e in self.education_levels]
            + ["Numeric: Age"]
        )
        self.is_fitted = True
        return self

    def transform_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("CareerFeatureEncoder must be fitted before transform.")
        skills_col = df["Skills_List"] if "Skills_List" in df.columns else df["Skills"].map(parse_semicolon_list)
        interests_col = (
            df["Interests_List"] if "Interests_List" in df.columns else df["Interests"].map(parse_semicolon_list)
        )
        x_skills = self.skill_binarizer.transform(skills_col.tolist()).astype(float)
        x_interests = self.interest_binarizer.transform(interests_col.tolist()).astype(float)

        edu_vals = df["Education"].astype(str).tolist()
        x_edu = np.zeros((len(edu_vals), len(self.education_levels)), dtype=float)
        edu_idx = {lvl: idx for idx, lvl in enumerate(self.education_levels)}
        for row_i, lvl in enumerate(edu_vals):
            if lvl in edu_idx:
                x_edu[row_i, edu_idx[lvl]] = 1.0

        x_age = df[["Age"]].to_numpy(dtype=float)
        return np.hstack([x_skills, x_interests, x_edu, x_age])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform_dataframe(df)

    def transform_single(
        self,
        age: int,
        education: str,
        skills: List[str],
        interests: List[str],
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("CareerFeatureEncoder must be fitted before transform.")
        valid_skills = [s for s in skills if s in set(self.skill_binarizer.classes_)]
        valid_interests = [i for i in interests if i in set(self.interest_binarizer.classes_)]
        x_skills = self.skill_binarizer.transform([valid_skills]).astype(float)
        x_interests = self.interest_binarizer.transform([valid_interests]).astype(float)
        x_edu = np.zeros((1, len(self.education_levels)), dtype=float)
        if education in self.education_levels:
            x_edu[0, self.education_levels.index(education)] = 1.0
        x_age = np.array([[float(age)]], dtype=float)
        return np.hstack([x_skills, x_interests, x_edu, x_age])

    @property
    def available_skills(self) -> List[str]:
        return sorted(self.skill_binarizer.classes_.tolist())

    @property
    def available_interests(self) -> List[str]:
        return sorted(self.interest_binarizer.classes_.tolist())


def _count_conflict_groups(df: pd.DataFrame) -> int:
    grouped = df.groupby(["Skills", "Interests"], sort=False)["Recommended_Career"].nunique()
    return int((grouped > 1).sum())


# [METODE LEARNING - Data Cleaning & Audit] Mengaudit 200 baris mentah dan membuang blok anomali CandidateID 101-200.
def clean_career_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, DatasetAuditReport]:
    """Audit raw Kaggle dataset and remove the corrupted cycling block (CandidateID > 100)."""
    df = raw_df.copy()
    unmapped = sorted(set(df["Recommended_Career"].astype(str)) - set(CAREER_TO_FAMILY.keys()))
    if unmapped:
        raise ValueError(f"Unmapped Recommended_Career values: {unmapped}")

    df["Career_Family"] = df["Recommended_Career"].map(CAREER_TO_FAMILY)
    df["Skills_List"] = df["Skills"].map(parse_semicolon_list)
    df["Interests_List"] = df["Interests"].map(parse_semicolon_list)

    raw_conflict_groups = _count_conflict_groups(df)

    clean_df = df[df["CandidateID"] <= 100].copy().reset_index(drop=True)
    noisy_df = df[df["CandidateID"] > 100].copy().reset_index(drop=True)
    clean_conflict_groups = _count_conflict_groups(clean_df)

    # Quantify label corruption in rows 101-200 using a Random Forest fitted on clean rows 1-100.
    audit_encoder = CareerFeatureEncoder().fit(clean_df)
    x_clean = audit_encoder.transform_dataframe(clean_df)
    y_clean = np.array(clean_df["Career_Family"].tolist(), dtype=object)
    rf_audit = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    rf_audit.fit(x_clean, y_clean)

    noisy_acc = 0.0
    if not noisy_df.empty:
        x_noisy = audit_encoder.transform_dataframe(noisy_df)
        y_noisy = np.array(noisy_df["Career_Family"].tolist(), dtype=object)
        noisy_acc = float(np.mean(rf_audit.predict(x_noisy) == y_noisy))

    unique_profiles = int(clean_df[["Skills", "Interests"]].drop_duplicates().shape[0])
    all_skills = set(s for row in clean_df["Skills_List"] for s in row)
    all_interests = set(i for row in clean_df["Interests_List"] for i in row)

    audit_report = DatasetAuditReport(
        raw_rows=int(len(df)),
        clean_rows=int(len(clean_df)),
        dropped_anomalous_rows=int(len(noisy_df)),
        unique_profiles=unique_profiles,
        num_skills=len(all_skills),
        num_interests=len(all_interests),
        num_specific_roles=int(clean_df["Recommended_Career"].nunique()),
        num_career_families=int(clean_df["Career_Family"].nunique()),
        raw_conflict_groups=raw_conflict_groups,
        clean_conflict_groups=clean_conflict_groups,
        noisy_half_accuracy_from_clean_rf=round(noisy_acc, 4),
    )
    return clean_df, audit_report


def _build_profiles(clean_df: pd.DataFrame) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    role_profiles: Dict[str, Dict] = {}
    for role, sub in clean_df.groupby("Recommended_Career"):
        skill_counts = Counter(s for row in sub["Skills_List"] for s in row)
        interest_counts = Counter(i for row in sub["Interests_List"] for i in row)
        role_profiles[str(role)] = {
            "family": CAREER_TO_FAMILY[str(role)],
            "count": int(len(sub)),
            "skills": [k for k, _ in skill_counts.most_common()],
            "interests": [k for k, _ in interest_counts.most_common()],
        }

    family_profiles: Dict[str, Dict] = {}
    for family, roles in CAREER_FAMILIES.items():
        sub = clean_df[clean_df["Career_Family"] == family]
        skill_counts = Counter(s for row in sub["Skills_List"] for s in row)
        interest_counts = Counter(i for row in sub["Interests_List"] for i in row)
        family_profiles[family] = {
            "roles": list(roles),
            "count": int(len(sub)),
            "skills": [k for k, _ in skill_counts.most_common()],
            "interests": [k for k, _ in interest_counts.most_common()],
        }

    return role_profiles, family_profiles


# [METODE LEARNING - Training & Cross-Validation] Melatih dan mengevaluasi Decision Tree, Random Forest, dan Gradient Boosting.
def train_and_evaluate_all(
    raw_csv_path: Path = DEFAULT_RAW_CAREER_CSV,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    assets_dir: Optional[Path] = DEFAULT_ASSETS_DIR,
) -> Dict:
    """Clean Kaggle dataset, benchmark 3 tree classifiers, fit final models, and persist artifacts."""
    raw_csv_path = Path(raw_csv_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_csv_path)
    clean_df, audit_report = clean_career_dataset(raw_df)

    encoder = CareerFeatureEncoder().fit(clean_df)
    x_clean = encoder.transform_dataframe(clean_df)
    # Cast to numpy object arrays to avoid pandas 3.x ArrowStringArray indexing bugs in sklearn CV.
    y_clean = np.array(clean_df["Career_Family"].tolist(), dtype=object)
    groups_clean = np.array(
        (clean_df["Skills"].astype(str) + "|" + clean_df["Interests"].astype(str)).tolist(),
        dtype=object,
    )

    raw_labeled = raw_df.copy()
    raw_labeled["Career_Family"] = raw_labeled["Recommended_Career"].map(CAREER_TO_FAMILY)
    raw_labeled["Skills_List"] = raw_labeled["Skills"].map(parse_semicolon_list)
    raw_labeled["Interests_List"] = raw_labeled["Interests"].map(parse_semicolon_list)
    raw_encoder = CareerFeatureEncoder().fit(raw_labeled)
    x_raw = raw_encoder.transform_dataframe(raw_labeled)
    y_raw = np.array(raw_labeled["Career_Family"].tolist(), dtype=object)
    groups_raw = np.array(
        (raw_labeled["Skills"].astype(str) + "|" + raw_labeled["Interests"].astype(str)).tolist(),
        dtype=object,
    )

    strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    group_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    class_labels = sorted(CAREER_FAMILIES.keys())

    fitted_models: Dict[str, object] = {}
    benchmarks: Dict[str, ModelBenchmark] = {}

    for model_key, (model_name, base_estimator) in MODEL_SPECS.items():
        cv_strat = cross_validate(
            clone(base_estimator),
            x_clean,
            y_clean,
            cv=strat_cv,
            scoring=[
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
            ],
        )
        oof_preds = cross_val_predict(clone(base_estimator), x_clean, y_clean, cv=strat_cv)
        cm = confusion_matrix(y_clean, oof_preds, labels=class_labels).tolist()

        cv_group = cross_validate(
            clone(base_estimator),
            x_clean,
            y_clean,
            cv=group_cv,
            groups=groups_clean,
            scoring=["accuracy", "f1_macro"],
        )

        cv_raw_strat = cross_validate(
            clone(base_estimator), x_raw, y_raw, cv=strat_cv, scoring=["accuracy"]
        )
        cv_raw_group = cross_validate(
            clone(base_estimator),
            x_raw,
            y_raw,
            cv=group_cv,
            groups=groups_raw,
            scoring=["accuracy"],
        )

        final_model = clone(base_estimator)
        t0 = time.perf_counter()
        final_model.fit(x_clean, y_clean)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _ = final_model.predict_proba(x_clean)
        pred_ms = (time.perf_counter() - t1) * 1000.0

        fitted_models[model_key] = final_model

        importances = getattr(final_model, "feature_importances_", np.zeros(len(encoder.feature_names)))
        feat_pairs = sorted(
            zip(encoder.feature_names, [float(v) for v in importances]),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_features = [(name, round(val, 5)) for name, val in feat_pairs[:20]]

        benchmarks[model_key] = ModelBenchmark(
            model_key=model_key,
            model_name=model_name,
            stratified_accuracy=round(float(cv_strat["test_accuracy"].mean()), 4),
            stratified_accuracy_std=round(float(cv_strat["test_accuracy"].std()), 4),
            stratified_f1_macro=round(float(cv_strat["test_f1_macro"].mean()), 4),
            stratified_f1_weighted=round(float(cv_strat["test_f1_weighted"].mean()), 4),
            stratified_precision_macro=round(float(cv_strat["test_precision_macro"].mean()), 4),
            stratified_recall_macro=round(float(cv_strat["test_recall_macro"].mean()), 4),
            grouped_accuracy=round(float(cv_group["test_accuracy"].mean()), 4),
            grouped_accuracy_std=round(float(cv_group["test_accuracy"].std()), 4),
            grouped_f1_macro=round(float(cv_group["test_f1_macro"].mean()), 4),
            raw_200_stratified_accuracy=round(float(cv_raw_strat["test_accuracy"].mean()), 4),
            raw_200_grouped_accuracy=round(float(cv_raw_group["test_accuracy"].mean()), 4),
            train_time_ms=round(train_ms, 2),
            predict_time_ms=round(pred_ms, 2),
            confusion_matrix=cm,
            class_labels=class_labels,
            top_features=top_features,
        )

    # Secondary Random Forest trained on all 32 specific roles for sub-role ranking.
    y_roles = np.array(clean_df["Recommended_Career"].tolist(), dtype=object)
    role_model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    role_model.fit(x_clean, y_roles)

    tree_rules_text = export_text(
        fitted_models["decision_tree"],
        feature_names=encoder.feature_names,
        max_depth=4,
    )

    role_profiles, family_profiles = _build_profiles(clean_df)

    bundle = {
        "encoder": encoder,
        "models": fitted_models,
        "role_model": role_model,
        "audit_report": audit_report,
        "benchmarks": benchmarks,
        "tree_rules_text": tree_rules_text,
        "role_profiles": role_profiles,
        "family_profiles": family_profiles,
        "class_labels": class_labels,
    }

    clean_export = clean_df.drop(columns=["Skills_List", "Interests_List"])
    clean_export.to_csv(processed_dir / "career_clean.csv", index=False)
    joblib.dump(bundle, processed_dir / "ml_bundle.joblib")

    summary = {
        "audit_report": asdict(audit_report),
        "benchmarks": {k: asdict(v) for k, v in benchmarks.items()},
    }
    with open(processed_dir / "ml_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if assets_dir is not None:
        assets_dir = Path(assets_dir)
        assets_dir.mkdir(parents=True, exist_ok=True)

        bench_rows = []
        raw_vs_clean_rows = []
        for bm in benchmarks.values():
            bench_rows.append(
                {
                    "model_key": bm.model_key,
                    "model": bm.model_name,
                    "stratified_accuracy": bm.stratified_accuracy,
                    "stratified_accuracy_std": bm.stratified_accuracy_std,
                    "stratified_precision_macro": bm.stratified_precision_macro,
                    "stratified_recall_macro": bm.stratified_recall_macro,
                    "stratified_f1_macro": bm.stratified_f1_macro,
                    "stratified_f1_weighted": bm.stratified_f1_weighted,
                    "grouped_accuracy": bm.grouped_accuracy,
                    "grouped_accuracy_std": bm.grouped_accuracy_std,
                    "grouped_f1_macro": bm.grouped_f1_macro,
                    "raw_200_stratified_accuracy": bm.raw_200_stratified_accuracy,
                    "raw_200_grouped_accuracy": bm.raw_200_grouped_accuracy,
                    "train_time_ms": bm.train_time_ms,
                    "predict_time_ms": bm.predict_time_ms,
                }
            )
            raw_vs_clean_rows.append(
                {
                    "model": bm.model_name,
                    "dataset": "Raw Kaggle (200 baris)",
                    "stratified_accuracy": bm.raw_200_stratified_accuracy,
                    "grouped_accuracy": bm.raw_200_grouped_accuracy,
                }
            )
            raw_vs_clean_rows.append(
                {
                    "model": bm.model_name,
                    "dataset": "Clean Terkurasi (100 baris)",
                    "stratified_accuracy": bm.stratified_accuracy,
                    "grouped_accuracy": bm.grouped_accuracy,
                }
            )
        pd.DataFrame(bench_rows).to_csv(assets_dir / "ml_benchmark_results.csv", index=False)
        pd.DataFrame(raw_vs_clean_rows).to_csv(assets_dir / "ml_raw_vs_clean.csv", index=False)

    return bundle


# [METODE LEARNING - Inference CareerPredictor] Memuat ml_bundle.joblib dan memprediksi domain, profesi, serta skill gap.
class CareerPredictor:
    """Inference wrapper for SkillPath v2 tree-based career classification models."""

    def __init__(
        self,
        bundle_path: Optional[Path] = None,
        raw_csv_path: Path = DEFAULT_RAW_CAREER_CSV,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
    ):
        self.processed_dir = Path(processed_dir)
        self.bundle_path = Path(bundle_path) if bundle_path else self.processed_dir / "ml_bundle.joblib"
        if not self.bundle_path.exists():
            bundle = train_and_evaluate_all(raw_csv_path=raw_csv_path, processed_dir=self.processed_dir)
        else:
            bundle = joblib.load(self.bundle_path)

        self.encoder: CareerFeatureEncoder = bundle["encoder"]
        self.models: Dict[str, object] = bundle["models"]
        self.role_model = bundle["role_model"]
        self.audit_report: DatasetAuditReport = bundle["audit_report"]
        self.benchmarks: Dict[str, ModelBenchmark] = bundle["benchmarks"]
        self.tree_rules_text: str = bundle["tree_rules_text"]
        self.role_profiles: Dict[str, Dict] = bundle["role_profiles"]
        self.family_profiles: Dict[str, Dict] = bundle["family_profiles"]
        self.class_labels: List[str] = bundle["class_labels"]

    @property
    def available_skills(self) -> List[str]:
        return self.encoder.available_skills

    @property
    def available_interests(self) -> List[str]:
        return self.encoder.available_interests

    @property
    def education_levels(self) -> List[str]:
        return list(self.encoder.education_levels)

    def _score_role_overlap(
        self,
        role: str,
        user_skills_lower: set,
        user_interests_lower: set,
    ) -> float:
        prof = self.role_profiles.get(role, {})
        role_skills = {s.lower() for s in prof.get("skills", [])}
        role_interests = {i.lower() for i in prof.get("interests", [])}
        s_score = len(user_skills_lower & role_skills) / max(1, len(role_skills))
        i_score = len(user_interests_lower & role_interests) / max(1, len(role_interests))
        if user_skills_lower and user_interests_lower:
            return 0.7 * s_score + 0.3 * i_score
        if user_skills_lower:
            return s_score
        return i_score

    def predict(
        self,
        age: int,
        education: str,
        skills: List[str],
        interests: List[str],
        model_key: str = "random_forest",
        top_k_families: int = 3,
    ) -> PredictionResult:
        if model_key not in self.models:
            raise ValueError(f"Unsupported model_key: {model_key}")
        model_name = MODEL_SPECS[model_key][0]

        clean_skills = [s.strip() for s in skills if s and s.strip()]
        clean_interests = [i.strip() for i in interests if i and i.strip()]
        if not clean_skills and not clean_interests:
            return PredictionResult(
                model_key=model_key,
                model_name=model_name,
                warning_message=(
                    "Pilih minimal satu keahlian atau satu minat karir agar model dapat "
                    "memprediksi domain karir Anda secara akurat."
                ),
            )

        x_vec = self.encoder.transform_single(age, education, clean_skills, clean_interests)
        model = self.models[model_key]
        fam_classes = [str(c) for c in model.classes_]
        fam_probs = model.predict_proba(x_vec)[0]

        role_classes = [str(c) for c in self.role_model.classes_]
        role_probs = self.role_model.predict_proba(x_vec)[0]
        role_prob_map = {rc: float(rp) for rc, rp in zip(role_classes, role_probs)}

        user_skills_lower = {s.lower() for s in clean_skills}
        user_interests_lower = {i.lower() for i in clean_interests}

        ranked_families = sorted(
            zip(fam_classes, [float(p) for p in fam_probs]),
            key=lambda kv: kv[1],
            reverse=True,
        )

        top_family_scores: List[CareerFamilyScore] = []
        for family, prob in ranked_families[: max(1, top_k_families)]:
            sub_roles: List[Tuple[str, float]] = []
            for role in CAREER_FAMILIES.get(family, []):
                rf_p = role_prob_map.get(role, 0.0)
                ov_p = self._score_role_overlap(role, user_skills_lower, user_interests_lower)
                combined = round(0.5 * rf_p + 0.5 * ov_p, 4)
                sub_roles.append((role, combined))
            sub_roles.sort(key=lambda kv: kv[1], reverse=True)
            top_family_scores.append(
                CareerFamilyScore(
                    family=family,
                    probability=round(prob, 4),
                    specific_roles=sub_roles,
                )
            )

        top_fam = top_family_scores[0]
        top_role, top_role_score = top_fam.specific_roles[0]

        # Build canonical skill alignment against top specific role + parent career family.
        role_canon_skills = list(self.role_profiles.get(top_role, {}).get("skills", []))
        fam_canon_skills = list(self.family_profiles.get(top_fam.family, {}).get("skills", []))
        ordered_target_skills: List[str] = []
        for s in role_canon_skills + fam_canon_skills:
            if s not in ordered_target_skills:
                ordered_target_skills.append(s)

        matched_skills = [s for s in ordered_target_skills if s.lower() in user_skills_lower]
        gap_skills = [s for s in ordered_target_skills if s.lower() not in user_skills_lower][:6]

        importances = getattr(model, "feature_importances_", np.zeros(len(self.encoder.feature_names)))
        active_indices = np.where(x_vec[0] > 0)[0]
        exp_feats: List[Tuple[str, float]] = []
        for idx in active_indices:
            fname = self.encoder.feature_names[idx]
            if fname == "Numeric: Age":
                continue
            exp_feats.append((fname, round(float(importances[idx]), 5)))
        exp_feats.sort(key=lambda kv: kv[1], reverse=True)

        return PredictionResult(
            model_key=model_key,
            model_name=model_name,
            top_families=top_family_scores,
            top_specific_role=top_role,
            top_specific_role_score=top_role_score,
            matched_skills=matched_skills,
            gap_skills=gap_skills,
            explanation_features=exp_feats[:10],
            recommended_courses=[],
            warning_message=None,
        )


if __name__ == "__main__":
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from core.ml_pipeline import train_and_evaluate_all as _run_train

    result_bundle = _run_train()
    rep = result_bundle["audit_report"]
    print(
        f"Audit: raw={rep.raw_rows}, clean={rep.clean_rows}, dropped={rep.dropped_anomalous_rows}, "
        f"raw_conflicts={rep.raw_conflict_groups}, clean_conflicts={rep.clean_conflict_groups}, "
        f"noisy_acc_from_clean_rf={rep.noisy_half_accuracy_from_clean_rf}"
    )
    for key, bm in result_bundle["benchmarks"].items():
        print(
            f"{bm.model_name:18s} | Strat5 acc={bm.stratified_accuracy:.4f} (±{bm.stratified_accuracy_std:.4f}) "
            f"f1m={bm.stratified_f1_macro:.4f} f1w={bm.stratified_f1_weighted:.4f} | "
            f"Group5 acc={bm.grouped_accuracy:.4f} f1m={bm.grouped_f1_macro:.4f} | "
            f"Raw200 Strat5={bm.raw_200_stratified_accuracy:.4f} | "
            f"train={bm.train_time_ms:.1f}ms pred={bm.predict_time_ms:.2f}ms"
        )
