from dataclasses import dataclass
from typing import Dict, List

from core.models import Course


OPTIMIZATION_MODES = ("fastest", "cheapest", "highest_readiness")


# Menghitung biaya langkah c(m) sesuai mode optimasi; nilainya wajib > 0 agar bebas siklus nol.
def compute_step_cost(course: Course, mode: str, role_id: str) -> float:
    """Return a strictly positive step cost so search graphs remain cycle-safe."""
    if mode == "fastest":
        return float(course.estimated_hours)
    if mode == "cheapest":
        # Tiny duration tie-breaker keeps free-audit modules strictly positive in cost.
        return float(course.cost_index) + 0.01 * float(course.estimated_hours)
    if mode == "highest_readiness":
        rel = course.role_relevance.get(role_id, 0.0)
        return float(course.estimated_hours) / (1.0 + 4.0 * float(rel))
    raise ValueError(f"Unsupported optimization mode: {mode}")


@dataclass(frozen=True)
class CompiledCourse:
    course: Course
    pre_mask: int
    add_mask: int
    step_cost: float


# Mengonversi skill menjadi integer bitmask 31-bit agar operasi prasyarat dan transisi berjalan O(1).
class CompiledSearchProblem:
    """Bitmask-compiled state space for fast, deterministic graph search."""

    def __init__(
        self,
        skill_ids: List[str],
        courses: List[Course],
        mode: str,
        role_id: str,
    ):
        self.skill_ids = list(skill_ids)
        self.skill_to_bit: Dict[str, int] = {
            sid: 1 << idx for idx, sid in enumerate(self.skill_ids)
        }
        self.bit_to_skill: Dict[int, str] = {
            1 << idx: sid for idx, sid in enumerate(self.skill_ids)
        }
        self.mode = mode
        self.role_id = role_id

        self.compiled_courses: List[CompiledCourse] = []
        # Map each single skill bit to courses that teach it for O(1) heuristic lookup.
        self.courses_by_skill_bit: Dict[int, List[CompiledCourse]] = {
            1 << idx: [] for idx in range(len(self.skill_ids))
        }

        for c in courses:
            pre_m = self.encode_skills(c.pre_skills)
            add_m = self.encode_skills(c.add_skills)
            if add_m == 0:
                continue
            cost = compute_step_cost(c, mode, role_id)
            cc = CompiledCourse(course=c, pre_mask=pre_m, add_mask=add_m, step_cost=cost)
            self.compiled_courses.append(cc)
            for idx in range(len(self.skill_ids)):
                bit = 1 << idx
                if add_m & bit:
                    self.courses_by_skill_bit[bit].append(cc)

        self.min_cost_by_skill_bit: Dict[int, float] = {}
        for bit, clist in self.courses_by_skill_bit.items():
            if clist:
                self.min_cost_by_skill_bit[bit] = min(cc.step_cost for cc in clist)
            else:
                self.min_cost_by_skill_bit[bit] = float("inf")

    def encode_skills(self, skills) -> int:
        mask = 0
        for sid in skills:
            if sid in self.skill_to_bit:
                mask |= self.skill_to_bit[sid]
        return mask

    def decode_mask(self, mask: int) -> List[str]:
        return [
            sid for idx, sid in enumerate(self.skill_ids) if mask & (1 << idx)
        ]


def _popcount(mask: int) -> int:
    # Use bin().count("1") for Python 3.9 compatibility alongside 3.10+ runtimes.
    return bin(mask).count("1")


# Fungsi heuristik admissible h(s): mengambil nilai terbesar antara Max-Cost dan Fractional Set-Cover.
def admissible_heuristic(
    state_mask: int,
    target_mask: int,
    problem: CompiledSearchProblem,
) -> float:
    """Compute a provably admissible lower bound combining max-cost and fractional set-cover."""
    rem_mask = target_mask & ~state_mask
    if rem_mask == 0:
        return 0.0

    max_single_cost = 0.0
    fractional_sum = 0.0

    temp = rem_mask
    while temp:
        bit = temp & -temp
        temp ^= bit

        min_single = problem.min_cost_by_skill_bit.get(bit, float("inf"))
        if min_single == float("inf"):
            return float("inf")
        if min_single > max_single_cost:
            max_single_cost = min_single

        best_frac = float("inf")
        for cc in problem.courses_by_skill_bit[bit]:
            covered = _popcount(cc.add_mask & rem_mask)
            if covered > 0:
                frac = cc.step_cost / float(covered)
                if frac < best_frac:
                    best_frac = frac
        fractional_sum += best_frac

    return max(max_single_cost, fractional_sum)
