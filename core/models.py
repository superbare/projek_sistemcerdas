from dataclasses import dataclass, field
from typing import Dict, List, Optional


# Representasi satu simpul keahlian kanonik beserta daftar prasyaratnya dalam graf DAG.
@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    description: str
    keywords: List[str]
    prerequisites: List[str]


# Representasi satu modul kursus Coursera yang menjadi aksi transisi di ruang pencarian.
@dataclass(frozen=True)
class Course:
    id: str
    name: str
    university: str
    difficulty: str
    rating: float
    url: str
    description: str
    add_skills: List[str]
    pre_skills: List[str]
    estimated_hours: int
    access_tier: str
    cost_index: int
    role_relevance: Dict[str, float]


# Representasi target profesi beserta daftar keahlian inti yang wajib dikuasai.
@dataclass(frozen=True)
class RoleTarget:
    id: str
    name: str
    source_category: str
    job_count: int
    description: str
    target_skills: List[str]
    skill_weights: Dict[str, float]


# Satu langkah modul pada jalur hasil pencarian beserta nilai g(n), h(n), dan f(n).
@dataclass
class SearchStep:
    step_number: int
    course: Course
    g_cost: float
    h_cost: float
    f_cost: float
    step_cost: float
    newly_acquired: List[str]
    cumulative_skills: List[str]


# Catatan satu iterasi ekspansi node untuk ditampilkan pada tabel inspeksi A*.
@dataclass
class TraceEntry:
    iteration: int
    action_course_id: str
    action_course_name: str
    g_cost: float
    h_cost: float
    f_cost: float
    skills_count: int
    remaining_target_count: int


# Paket keluaran lengkap dari satu eksekusi algoritma pencarian (dipakai UI dan benchmark).
@dataclass
class SearchResult:
    algorithm: str
    mode: str
    found: bool
    steps: List[SearchStep] = field(default_factory=list)
    total_cost: float = 0.0
    total_hours: int = 0
    total_cost_index: int = 0
    avg_relevance: float = 0.0
    nodes_expanded: int = 0
    nodes_generated: int = 0
    execution_time_ms: float = 0.0
    terminated_early: bool = False
    termination_reason: Optional[str] = None
    trace: List[TraceEntry] = field(default_factory=list)
    bottleneck_skills: List[str] = field(default_factory=list)
    already_satisfied: bool = False
