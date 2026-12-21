from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class DatasetAuditReport:
    """Summary of raw dataset quality audit and anomaly filtering."""

    raw_rows: int
    clean_rows: int
    dropped_anomalous_rows: int
    unique_profiles: int
    num_skills: int
    num_interests: int
    num_specific_roles: int
    num_career_families: int
    raw_conflict_groups: int
    clean_conflict_groups: int
    noisy_half_accuracy_from_clean_rf: float


@dataclass(frozen=True)
class ModelBenchmark:
    """Cross-validation and timing metrics for one tree-based classifier."""

    model_key: str
    model_name: str
    stratified_accuracy: float
    stratified_accuracy_std: float
    stratified_f1_macro: float
    stratified_f1_weighted: float
    stratified_precision_macro: float
    stratified_recall_macro: float
    grouped_accuracy: float
    grouped_accuracy_std: float
    grouped_f1_macro: float
    raw_200_stratified_accuracy: float
    raw_200_grouped_accuracy: float
    train_time_ms: float
    predict_time_ms: float
    confusion_matrix: List[List[int]]
    class_labels: List[str]
    top_features: List[Tuple[str, float]]


@dataclass(frozen=True)
class CareerFamilyScore:
    """Probability score for a career family and ranked specific sub-roles."""

    family: str
    probability: float
    specific_roles: List[Tuple[str, float]]


@dataclass(frozen=True)
class RecommendedCourse:
    """Curated Coursera course recommended to close predicted skill gaps."""

    name: str
    university: str
    difficulty: str
    rating: float
    url: str
    description: str
    skills_raw: str
    estimated_hours: int
    access_tier: str
    cost_index: int
    relevance_score: float
    matched_gap_skills: List[str] = field(default_factory=list)


@dataclass
class PredictionResult:
    """Complete output returned by CareerPredictor for one user profile."""

    model_key: str
    model_name: str
    top_families: List[CareerFamilyScore] = field(default_factory=list)
    top_specific_role: str = ""
    top_specific_role_score: float = 0.0
    matched_skills: List[str] = field(default_factory=list)
    gap_skills: List[str] = field(default_factory=list)
    explanation_features: List[Tuple[str, float]] = field(default_factory=list)
    recommended_courses: List[RecommendedCourse] = field(default_factory=list)
    warning_message: Optional[str] = None
