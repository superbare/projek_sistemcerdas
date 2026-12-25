import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.ml_models import RecommendedCourse
from core.ml_pipeline import (
    CAREER_FAMILIES,
    CAREER_TO_FAMILY,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_CAREER_CSV,
    ROOT_DIR,
    parse_semicolon_list,
)


DIFFICULTY_OFFSET_HOURS: Dict[str, int] = {
    "Beginner": 0,
    "Conversant": 1,
    "Intermediate": 3,
    "Advanced": 5,
}

DIFFICULTY_COST: Dict[str, Tuple[str, int]] = {
    "Beginner": ("Gratis (Audit)", 0),
    "Conversant": ("Gratis (Audit)", 0),
    "Intermediate": ("Sertifikat Menengah", 40),
    "Advanced": ("Spesialisasi Lanjutan", 60),
}

# [SUMBER DATA] Lokasi katalog mentah Coursera (3.522 baris) dan katalog terkurasi JSON (526 kursus).
DEFAULT_RAW_COURSERA_CSV = ROOT_DIR / "data" / "raw" / "coursera_courses.csv"
DEFAULT_CATALOG_JSON = DEFAULT_PROCESSED_DIR / "coursera_catalog_ml.json"


def _compute_course_hours_and_cost(difficulty: str, description: str) -> Tuple[int, str, int]:
    word_count = len(str(description).split())
    offset = DIFFICULTY_OFFSET_HOURS.get(difficulty, 2)
    hours = 6 + min(26, math.floor(word_count / 10)) + offset
    access_tier, cost_index = DIFFICULTY_COST.get(difficulty, ("Sertifikat Menengah", 40))
    return int(hours), access_tier, int(cost_index)


# [METODE LEARNING - Content-Based TF-IDF] Mengkurasi kursus Coursera per domain karir menggunakan TfidfVectorizer + cosine similarity.
def build_coursera_catalog(
    raw_csv_path: Path = DEFAULT_RAW_COURSERA_CSV,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    career_clean_df: Optional[pd.DataFrame] = None,
    top_per_family: int = 75,
) -> List[Dict]:
    """Curate top relevant Coursera courses covering all 8 Career Families via TF-IDF."""
    raw_csv_path = Path(raw_csv_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if career_clean_df is None:
        clean_csv = processed_dir / "career_clean.csv"
        if clean_csv.exists():
            career_clean_df = pd.read_csv(clean_csv)
        else:
            raw_career = pd.read_csv(DEFAULT_RAW_CAREER_CSV)
            career_clean_df = raw_career[raw_career["CandidateID"] <= 100].copy()
            career_clean_df["Career_Family"] = career_clean_df["Recommended_Career"].map(CAREER_TO_FAMILY)

    if "Career_Family" not in career_clean_df.columns:
        career_clean_df = career_clean_df.copy()
        career_clean_df["Career_Family"] = career_clean_df["Recommended_Career"].map(CAREER_TO_FAMILY)

    cc = pd.read_csv(raw_csv_path)
    cc = cc[cc["Difficulty Level"].isin(DIFFICULTY_OFFSET_HOURS.keys())].copy()
    cc["Course Rating"] = pd.to_numeric(cc["Course Rating"], errors="coerce")
    cc = cc[cc["Course Rating"] >= 4.0].copy()
    cc = cc[~cc["Course Name"].fillna("").astype(str).str.contains(r"\?", regex=True)].copy()
    cc = cc.drop_duplicates(subset=["Course Name"]).reset_index(drop=True)

    cc["doc"] = (
        cc["Course Name"].fillna("").astype(str)
        + " "
        + cc["Skills"].fillna("").astype(str)
        + " "
        + cc["Course Description"].fillna("").astype(str)
    ).str.lower()

    vec = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
    course_matrix = vec.fit_transform(cc["doc"].tolist())

    selected_indices: Dict[int, List[str]] = {}
    for family, roles in CAREER_FAMILIES.items():
        sub = career_clean_df[career_clean_df["Career_Family"] == family]
        skills_text = " ".join(
            " ".join(parse_semicolon_list(s)) for s in sub["Skills"].tolist()
        )
        query_text = f"{family} {' '.join(roles)} {skills_text}".lower()
        q_vec = vec.transform([query_text])
        sims = cosine_similarity(q_vec, course_matrix).ravel()
        top_idx = np.argsort(sims)[::-1][:top_per_family]
        for idx in top_idx:
            i = int(idx)
            selected_indices.setdefault(i, []).append(family)

    catalog: List[Dict] = []
    for idx in sorted(selected_indices.keys()):
        row = cc.iloc[idx]
        diff = str(row["Difficulty Level"]).strip()
        desc = str(row["Course Description"]).strip() if pd.notna(row["Course Description"]) else ""
        hours, access_tier, cost_index = _compute_course_hours_and_cost(diff, desc)
        catalog.append(
            {
                "name": str(row["Course Name"]).strip(),
                "university": str(row["University"]).strip() if pd.notna(row["University"]) else "Coursera Partner",
                "difficulty": diff,
                "rating": round(float(row["Course Rating"]), 2),
                "url": str(row["Course URL"]).strip() if pd.notna(row["Course URL"]) else "",
                "description": desc[:420],
                "skills_raw": str(row["Skills"]).strip() if pd.notna(row["Skills"]) else "",
                "estimated_hours": hours,
                "access_tier": access_tier,
                "cost_index": cost_index,
                "families": selected_indices[idx],
            }
        )

    out_path = processed_dir / "coursera_catalog_ml.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
    return catalog


# [METODE LEARNING - CourseRecommender] Memperingkatkan kursus penutup skill gap dengan TF-IDF cosine similarity.
class CourseRecommender:
    """TF-IDF cosine recommender matching predicted career & skill gaps to Coursera courses."""

    def __init__(
        self,
        catalog_path: Optional[Path] = None,
        raw_coursera_csv: Path = DEFAULT_RAW_COURSERA_CSV,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
    ):
        self.processed_dir = Path(processed_dir)
        self.catalog_path = Path(catalog_path) if catalog_path else self.processed_dir / "coursera_catalog_ml.json"
        if not self.catalog_path.exists():
            self.catalog: List[Dict] = build_coursera_catalog(
                raw_csv_path=raw_coursera_csv,
                processed_dir=self.processed_dir,
            )
        else:
            with open(self.catalog_path, "r", encoding="utf-8") as f:
                self.catalog = json.load(f)

        self._docs = [
            f"{c['name']} {c['skills_raw']} {c['description']}".lower()
            for c in self.catalog
        ]
        self._vectorizer = TfidfVectorizer(
            stop_words="english", max_features=5000, ngram_range=(1, 2)
        )
        self._matrix = self._vectorizer.fit_transform(self._docs)

    def recommend(
        self,
        predicted_family: str,
        predicted_role: str,
        gap_skills: List[str],
        user_skills: List[str],
        free_only: bool = False,
        max_course_hours: Optional[int] = None,
        min_rating: float = 4.0,
        top_n: int = 6,
    ) -> List[RecommendedCourse]:
        del user_skills  # Reserved for future down-ranking of already mastered course titles.
        if not self.catalog:
            return []

        eligible_indices: List[int] = []
        for idx, c in enumerate(self.catalog):
            if free_only and int(c["cost_index"]) > 0:
                continue
            if max_course_hours is not None and int(c["estimated_hours"]) > max_course_hours:
                continue
            if float(c["rating"]) < min_rating:
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return []

        gap_str = " ".join(gap_skills)
        # Weight predicted specific role and gap skills twice as strongly as parent family name.
        query = f"{predicted_role} {predicted_role} {gap_str} {gap_str} {predicted_family}".strip().lower()
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix[eligible_indices]).ravel()

        scored: List[Tuple[float, float, int]] = []
        for local_i, idx in enumerate(eligible_indices):
            c = self.catalog[idx]
            sim = float(sims[local_i])
            family_bonus = 0.03 if predicted_family in c.get("families", []) else 0.0
            rating_bonus = 0.01 * max(0.0, float(c["rating"]) - 4.0)
            scored.append((sim + family_bonus + rating_bonus, sim, idx))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: List[RecommendedCourse] = []
        for _rank_score, raw_sim, idx in scored[:top_n]:
            c = self.catalog[idx]
            doc_text = self._docs[idx]
            matched_gaps = [g for g in gap_skills if g.lower() in doc_text]
            results.append(
                RecommendedCourse(
                    name=c["name"],
                    university=c["university"],
                    difficulty=c["difficulty"],
                    rating=float(c["rating"]),
                    url=c["url"],
                    description=c["description"],
                    skills_raw=c["skills_raw"],
                    estimated_hours=int(c["estimated_hours"]),
                    access_tier=c["access_tier"],
                    cost_index=int(c["cost_index"]),
                    relevance_score=round(raw_sim, 4),
                    matched_gap_skills=matched_gaps,
                )
            )
        return results


if __name__ == "__main__":
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from core.course_recommender import build_coursera_catalog as _build_catalog

    items = _build_catalog()
    print(f"Curated Coursera catalog saved: {len(items)} unique courses.")
