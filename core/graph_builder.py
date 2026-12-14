import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from core.models import Course, RoleTarget, Skill


# Memuat seluruh data JSON hasil kurasi (skill, kursus, dan target profesi) ke memori.
class KnowledgeBase:
    """In-memory repository of curated skills, courses, and target career roles."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.skills: Dict[str, Skill] = {}
        self.skill_list: List[Skill] = []
        self.courses: List[Course] = []
        self.roles: Dict[str, RoleTarget] = {}
        self.role_list: List[RoleTarget] = []
        self._load()

    def _load(self) -> None:
        with open(self.data_dir / "skills_taxonomy.json", "r", encoding="utf-8") as f:
            raw_skills = json.load(f)
        for item in raw_skills:
            skill = Skill(**item)
            self.skills[skill.id] = skill
            self.skill_list.append(skill)

        with open(self.data_dir / "courses_catalog.json", "r", encoding="utf-8") as f:
            raw_courses = json.load(f)
        self.courses = [Course(**item) for item in raw_courses]

        with open(self.data_dir / "role_targets.json", "r", encoding="utf-8") as f:
            raw_roles = json.load(f)
        for item in raw_roles:
            role = RoleTarget(**item)
            self.roles[role.id] = role
            self.role_list.append(role)

    # Membentuk graf berarah prasyarat skill menggunakan NetworkX untuk validasi DAG dan visualisasi.
    def build_skill_dag(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        for skill in self.skill_list:
            graph.add_node(skill.id, label=skill.name, category=skill.category)
            for pre in skill.prerequisites:
                graph.add_edge(pre, skill.id)
        return graph

    # Menyaring katalog kursus sesuai batasan pengguna (gratis saja, batas jam, dan rating minimal).
    def filter_courses(
        self,
        free_only: bool = False,
        max_course_hours: Optional[int] = None,
        min_rating: float = 4.0,
    ) -> List[Course]:
        filtered: List[Course] = []
        for c in self.courses:
            if free_only and c.cost_index > 0:
                continue
            if max_course_hours is not None and c.estimated_hours > max_course_hours:
                continue
            if c.rating < min_rating:
                continue
            filtered.append(c)
        return filtered

    # Menghitung himpunan maksimal skill yang bisa dicapai dari profil awal dengan kursus tersisa.
    def compute_reachable_skills(
        self, initial_skills: Set[str], courses: List[Course]
    ) -> Set[str]:
        """Compute the fixpoint set of skills attainable under a filtered course catalog."""
        known = set(initial_skills)
        changed = True
        while changed:
            changed = False
            for c in courses:
                if set(c.pre_skills).issubset(known):
                    new_skills = set(c.add_skills) - known
                    if new_skills:
                        known.update(new_skills)
                        changed = True
        return known

    # Melacak mundur prasyarat yang terblokir untuk menamai bottleneck skill saat jalur tidak ditemukan.
    def diagnose_bottlenecks(
        self,
        initial_skills: Set[str],
        target_skills: Set[str],
        filtered_courses: List[Course],
    ) -> Tuple[List[str], List[str]]:
        """Identify which target skills or prerequisites are unreachable under active filters."""
        reachable = self.compute_reachable_skills(initial_skills, filtered_courses)
        missing_targets = sorted(target_skills - reachable)
        if not missing_targets:
            return [], []

        # Walk backward through skill prerequisites to find the earliest blocked root skill.
        required_closure: Set[str] = set(missing_targets)
        queue = list(missing_targets)
        while queue:
            sid = queue.pop(0)
            for pre in self.skills[sid].prerequisites:
                if pre not in reachable and pre not in required_closure:
                    required_closure.add(pre)
                    queue.append(pre)

        root_blockers: List[str] = []
        for sid in sorted(required_closure):
            pres = set(self.skills[sid].prerequisites)
            if pres.issubset(reachable):
                root_blockers.append(sid)

        return missing_targets, root_blockers or missing_targets
