from collections import deque
import heapq
import time
from typing import Dict, List, Optional, Set, Tuple

from core.graph_builder import KnowledgeBase
from core.heuristics import CompiledCourse, CompiledSearchProblem, _popcount, admissible_heuristic
from core.models import Course, SearchResult, SearchStep, TraceEntry


# Menyusun ulang urutan modul dari node tujuan kembali ke node awal memakai peta parent.
def _reconstruct_steps(
    parent_map: Dict[int, Optional[Tuple[int, CompiledCourse, float, float, float]]],
    goal_mask: int,
    problem: CompiledSearchProblem,
) -> List[SearchStep]:
    chain: List[Tuple[int, int, CompiledCourse, float, float, float]] = []
    curr = goal_mask
    while parent_map.get(curr) is not None:
        prev_mask, cc, g_val, h_val, f_val = parent_map[curr]  # type: ignore[misc]
        chain.append((prev_mask, curr, cc, g_val, h_val, f_val))
        curr = prev_mask
    chain.reverse()

    steps: List[SearchStep] = []
    for idx, (prev_mask, next_mask, cc, g_val, h_val, f_val) in enumerate(chain, start=1):
        new_mask = next_mask & ~prev_mask
        steps.append(
            SearchStep(
                step_number=idx,
                course=cc.course,
                g_cost=round(g_val, 4),
                h_cost=round(h_val, 4),
                f_cost=round(f_val, 4),
                step_cost=round(cc.step_cost, 4),
                newly_acquired=problem.decode_mask(new_mask),
                cumulative_skills=problem.decode_mask(next_mask),
            )
        )
    return steps


def _finalize_result(
    algorithm: str,
    mode: str,
    role_id: str,
    found: bool,
    steps: List[SearchStep],
    nodes_expanded: int,
    nodes_generated: int,
    start_time: float,
    trace: List[TraceEntry],
    terminated_early: bool = False,
    termination_reason: Optional[str] = None,
    already_satisfied: bool = False,
    bottleneck_skills: Optional[List[str]] = None,
) -> SearchResult:
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    if not found:
        return SearchResult(
            algorithm=algorithm,
            mode=mode,
            found=False,
            nodes_expanded=nodes_expanded,
            nodes_generated=nodes_generated,
            execution_time_ms=elapsed_ms,
            terminated_early=terminated_early,
            termination_reason=termination_reason,
            trace=trace,
            bottleneck_skills=bottleneck_skills or [],
        )

    total_hours = sum(s.course.estimated_hours for s in steps)
    total_cost_idx = sum(s.course.cost_index for s in steps)
    total_cost = round(steps[-1].g_cost, 4) if steps else 0.0
    avg_rel = (
        round(
            sum(s.course.role_relevance.get(role_id, 0.0) for s in steps) / len(steps),
            4,
        )
        if steps
        else 1.0
    )
    return SearchResult(
        algorithm=algorithm,
        mode=mode,
        found=True,
        steps=steps,
        total_cost=total_cost,
        total_hours=total_hours,
        total_cost_index=total_cost_idx,
        avg_relevance=avg_rel,
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        execution_time_ms=elapsed_ms,
        terminated_early=terminated_early,
        termination_reason=termination_reason,
        trace=trace,
        already_satisfied=already_satisfied,
    )


# Mengumpulkan skill prasyarat yang relevan ke target agar pencarian fokus pada jalur yang berguna.
def _relevant_skill_cone(
    kb: KnowledgeBase, target_skills: Set[str]
) -> Set[str]:
    cone: Set[str] = set(target_skills)
    queue = list(target_skills)
    while queue:
        sid = queue.pop(0)
        if sid in kb.skills:
            for pre in kb.skills[sid].prerequisites:
                if pre not in cone:
                    cone.add(pre)
                    queue.append(pre)
    return cone


def _prepare_problem(
    kb: KnowledgeBase,
    initial_skills: Set[str],
    target_skills: Set[str],
    courses: List[Course],
    mode: str,
    role_id: str,
    restrict_to_cone: bool = True,
) -> Tuple[CompiledSearchProblem, int, int]:
    if restrict_to_cone:
        cone = _relevant_skill_cone(kb, target_skills)
        # Keep only courses that contribute at least one skill inside the target prerequisite cone.
        relevant_courses = [
            c for c in courses if any(sid in cone for sid in c.add_skills)
        ]
    else:
        relevant_courses = courses

    skill_ids = [s.id for s in kb.skill_list]
    problem = CompiledSearchProblem(skill_ids, relevant_courses, mode, role_id)
    initial_mask = problem.encode_skills(initial_skills)
    target_mask = problem.encode_skills(target_skills)
    return problem, initial_mask, target_mask


# Mesin utama A* Search (use_heuristic=True) sekaligus Dijkstra/UCS (use_heuristic=False).
def run_best_first_search(
    kb: KnowledgeBase,
    initial_skills: Set[str],
    target_skills: Set[str],
    courses: List[Course],
    mode: str,
    role_id: str,
    use_heuristic: bool = True,
    heuristic_weight: float = 1.0,
    max_expansions: int = 25000,
    restrict_to_cone: bool = True,
) -> SearchResult:
    """Run A* (use_heuristic=True) or Dijkstra Uniform-Cost Search (use_heuristic=False)."""
    algo_name = "A* Search" if use_heuristic else "Dijkstra (UCS)"
    if use_heuristic and heuristic_weight != 1.0:
        algo_name = f"Weighted A* (w={heuristic_weight})"

    start_time = time.perf_counter()
    problem, initial_mask, target_mask = _prepare_problem(
        kb, initial_skills, target_skills, courses, mode, role_id, restrict_to_cone
    )

    if (initial_mask & target_mask) == target_mask:
        return _finalize_result(
            algo_name, mode, role_id, True, [], 0, 0, start_time, [], already_satisfied=True
        )

    h0 = (
        admissible_heuristic(initial_mask, target_mask, problem) * heuristic_weight
        if use_heuristic
        else 0.0
    )
    if h0 == float("inf"):
        _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
        return _finalize_result(
            algo_name,
            mode,
            role_id,
            False,
            [],
            0,
            0,
            start_time,
            [],
            termination_reason="Target skill tidak dapat dijangkau dengan filter aktif.",
            bottleneck_skills=blockers,
        )

    # Antrean prioritas (min-heap) mengurutkan node berdasarkan nilai f(n) = g(n) + h(n) terkecil.
    tie = 0
    frontier: List[Tuple[float, float, int, float, int]] = [(h0, h0, tie, 0.0, initial_mask)]
    best_g: Dict[int, float] = {initial_mask: 0.0}
    parent_map: Dict[int, Optional[Tuple[int, CompiledCourse, float, float, float]]] = {
        initial_mask: None
    }
    trace: List[TraceEntry] = []

    nodes_expanded = 0
    nodes_generated = 1

    while frontier:
        f_val, h_val, _, g_val, state_mask = heapq.heappop(frontier)
        if g_val > best_g.get(state_mask, float("inf")) + 1e-9:
            continue

        if (state_mask & target_mask) == target_mask:
            steps = _reconstruct_steps(parent_map, state_mask, problem)
            return _finalize_result(
                algo_name,
                mode,
                role_id,
                True,
                steps,
                nodes_expanded,
                nodes_generated,
                start_time,
                trace,
            )

        if nodes_expanded >= max_expansions:
            _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
            return _finalize_result(
                algo_name,
                mode,
                role_id,
                False,
                [],
                nodes_expanded,
                nodes_generated,
                start_time,
                trace,
                terminated_early=True,
                termination_reason=f"Batas pengaman ekspansi ({max_expansions}) tercapai.",
                bottleneck_skills=blockers,
            )

        nodes_expanded += 1
        if len(trace) < 250:
            parent_info = parent_map.get(state_mask)
            course_id = parent_info[1].course.id if parent_info else "START"
            course_name = parent_info[1].course.name if parent_info else "Profil Awal"
            trace.append(
                TraceEntry(
                    iteration=nodes_expanded,
                    action_course_id=course_id,
                    action_course_name=course_name,
                    g_cost=round(g_val, 3),
                    h_cost=round(h_val, 3),
                    f_cost=round(f_val, 3),
                    skills_count=_popcount(state_mask),
                    remaining_target_count=_popcount(target_mask & ~state_mask),
                )
            )

        for cc in problem.compiled_courses:
            if (state_mask & cc.pre_mask) != cc.pre_mask:
                continue
            next_mask = state_mask | cc.add_mask
            if next_mask == state_mask:
                continue

            new_g = g_val + cc.step_cost
            if new_g + 1e-9 >= best_g.get(next_mask, float("inf")):
                continue

            new_h = (
                admissible_heuristic(next_mask, target_mask, problem) * heuristic_weight
                if use_heuristic
                else 0.0
            )
            if new_h == float("inf"):
                continue

            new_f = new_g + new_h
            best_g[next_mask] = new_g
            parent_map[next_mask] = (state_mask, cc, new_g, new_h, new_f)
            tie += 1
            nodes_generated += 1
            heapq.heappush(frontier, (new_f, new_h, tie, new_g, next_mask))

    _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
    return _finalize_result(
        algo_name,
        mode,
        role_id,
        False,
        [],
        nodes_expanded,
        nodes_generated,
        start_time,
        trace,
        termination_reason="Tidak ada kombinasi kursus yang memenuhi prasyarat dan filter aktif.",
        bottleneck_skills=blockers,
    )


# Pembanding Uninformed BFS: mencari jumlah modul paling sedikit tanpa membaca bobot jam/biaya.
def run_bfs(
    kb: KnowledgeBase,
    initial_skills: Set[str],
    target_skills: Set[str],
    courses: List[Course],
    mode: str,
    role_id: str,
    max_expansions: int = 12000,
    restrict_to_cone: bool = True,
) -> SearchResult:
    """Run Uninformed Breadth-First Search (minimizes course count, ignores step costs)."""
    algo_name = "BFS (Uninformed)"
    start_time = time.perf_counter()
    problem, initial_mask, target_mask = _prepare_problem(
        kb, initial_skills, target_skills, courses, mode, role_id, restrict_to_cone
    )

    if (initial_mask & target_mask) == target_mask:
        return _finalize_result(
            algo_name, mode, role_id, True, [], 0, 0, start_time, [], already_satisfied=True
        )

    queue = deque([(initial_mask, 0.0)])
    visited: Set[int] = {initial_mask}
    parent_map: Dict[int, Optional[Tuple[int, CompiledCourse, float, float, float]]] = {
        initial_mask: None
    }
    trace: List[TraceEntry] = []
    nodes_expanded = 0
    nodes_generated = 1

    while queue:
        state_mask, g_val = queue.popleft()
        if (state_mask & target_mask) == target_mask:
            steps = _reconstruct_steps(parent_map, state_mask, problem)
            return _finalize_result(
                algo_name,
                mode,
                role_id,
                True,
                steps,
                nodes_expanded,
                nodes_generated,
                start_time,
                trace,
            )

        if nodes_expanded >= max_expansions:
            _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
            return _finalize_result(
                algo_name,
                mode,
                role_id,
                False,
                [],
                nodes_expanded,
                nodes_generated,
                start_time,
                trace,
                terminated_early=True,
                termination_reason=f"Batas pengaman ekspansi BFS ({max_expansions} node) tercapai.",
                bottleneck_skills=blockers,
            )

        nodes_expanded += 1
        if len(trace) < 250:
            parent_info = parent_map.get(state_mask)
            course_id = parent_info[1].course.id if parent_info else "START"
            course_name = parent_info[1].course.name if parent_info else "Profil Awal"
            trace.append(
                TraceEntry(
                    iteration=nodes_expanded,
                    action_course_id=course_id,
                    action_course_name=course_name,
                    g_cost=round(g_val, 3),
                    h_cost=0.0,
                    f_cost=round(g_val, 3),
                    skills_count=_popcount(state_mask),
                    remaining_target_count=_popcount(target_mask & ~state_mask),
                )
            )

        for cc in problem.compiled_courses:
            if (state_mask & cc.pre_mask) != cc.pre_mask:
                continue
            next_mask = state_mask | cc.add_mask
            if next_mask == state_mask or next_mask in visited:
                continue
            visited.add(next_mask)
            new_g = g_val + cc.step_cost
            parent_map[next_mask] = (state_mask, cc, new_g, 0.0, new_g)
            nodes_generated += 1
            if (next_mask & target_mask) == target_mask:
                steps = _reconstruct_steps(parent_map, next_mask, problem)
                return _finalize_result(
                    algo_name,
                    mode,
                    role_id,
                    True,
                    steps,
                    nodes_expanded,
                    nodes_generated,
                    start_time,
                    trace,
                )
            queue.append((next_mask, new_g))

    _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
    return _finalize_result(
        algo_name,
        mode,
        role_id,
        False,
        [],
        nodes_expanded,
        nodes_generated,
        start_time,
        trace,
        termination_reason="BFS tidak menemukan jalur yang memenuhi filter aktif.",
        bottleneck_skills=blockers,
    )


# Beam Search: pencarian heuristik hemat memori yang menyimpan beta kandidat terbaik per kedalaman.
def run_beam_search(
    kb: KnowledgeBase,
    initial_skills: Set[str],
    target_skills: Set[str],
    courses: List[Course],
    mode: str,
    role_id: str,
    beam_width: int = 5,
    max_depth: int = 20,
    restrict_to_cone: bool = True,
) -> SearchResult:
    """Run bounded-memory Beam Search retaining top-beta partial paths per depth."""
    algo_name = f"Beam Search (beta={beam_width})"
    start_time = time.perf_counter()
    problem, initial_mask, target_mask = _prepare_problem(
        kb, initial_skills, target_skills, courses, mode, role_id, restrict_to_cone
    )

    if (initial_mask & target_mask) == target_mask:
        return _finalize_result(
            algo_name, mode, role_id, True, [], 0, 0, start_time, [], already_satisfied=True
        )

    h0 = admissible_heuristic(initial_mask, target_mask, problem)
    if h0 == float("inf"):
        _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
        return _finalize_result(
            algo_name,
            mode,
            role_id,
            False,
            [],
            0,
            0,
            start_time,
            [],
            termination_reason="Target skill tidak dapat dijangkau dengan filter aktif.",
            bottleneck_skills=blockers,
        )

    # Track paths explicitly per beam slot so pruning never breaks parent references.
    beam: List[Tuple[float, float, float, int, List[Tuple[int, int, CompiledCourse, float, float, float]]]] = [
        (h0, h0, 0.0, initial_mask, [])
    ]
    best_goal: Optional[
        Tuple[float, List[Tuple[int, int, CompiledCourse, float, float, float]]]
    ] = None
    best_seen_g: Dict[int, float] = {initial_mask: 0.0}
    trace: List[TraceEntry] = []
    nodes_expanded = 0
    nodes_generated = 1

    for _depth in range(max_depth):
        if not beam:
            break

        next_candidates: Dict[
            int,
            Tuple[float, float, float, int, List[Tuple[int, int, CompiledCourse, float, float, float]]],
        ] = {}

        for f_val, h_val, g_val, state_mask, history in beam:
            if best_goal is not None and g_val >= best_goal[0]:
                continue

            nodes_expanded += 1
            if len(trace) < 250:
                last_course = history[-1][2].course if history else None
                trace.append(
                    TraceEntry(
                        iteration=nodes_expanded,
                        action_course_id=last_course.id if last_course else "START",
                        action_course_name=last_course.name if last_course else "Profil Awal",
                        g_cost=round(g_val, 3),
                        h_cost=round(h_val, 3),
                        f_cost=round(f_val, 3),
                        skills_count=_popcount(state_mask),
                        remaining_target_count=_popcount(target_mask & ~state_mask),
                    )
                )

            for cc in problem.compiled_courses:
                if (state_mask & cc.pre_mask) != cc.pre_mask:
                    continue
                next_mask = state_mask | cc.add_mask
                if next_mask == state_mask:
                    continue

                new_g = g_val + cc.step_cost
                if best_goal is not None and new_g >= best_goal[0]:
                    continue
                if new_g + 1e-9 >= best_seen_g.get(next_mask, float("inf")):
                    continue

                new_h = admissible_heuristic(next_mask, target_mask, problem)
                if new_h == float("inf"):
                    continue

                new_f = new_g + new_h
                new_history = history + [(state_mask, next_mask, cc, new_g, new_h, new_f)]
                nodes_generated += 1
                best_seen_g[next_mask] = new_g

                if (next_mask & target_mask) == target_mask:
                    if best_goal is None or new_g < best_goal[0]:
                        best_goal = (new_g, new_history)
                    continue

                prev_cand = next_candidates.get(next_mask)
                if prev_cand is None or new_f < prev_cand[0]:
                    next_candidates[next_mask] = (
                        new_f,
                        new_h,
                        new_g,
                        next_mask,
                        new_history,
                    )

        sorted_cands = sorted(next_candidates.values(), key=lambda x: (x[0], x[1], x[2]))
        beam = sorted_cands[: max(1, beam_width)]

    if best_goal is None:
        _, blockers = kb.diagnose_bottlenecks(initial_skills, target_skills, courses)
        return _finalize_result(
            algo_name,
            mode,
            role_id,
            False,
            [],
            nodes_expanded,
            nodes_generated,
            start_time,
            trace,
            termination_reason=f"Beam Search (beta={beam_width}) tidak mencapai target dalam {max_depth} langkah.",
            bottleneck_skills=blockers,
        )

    steps: List[SearchStep] = []
    for idx, (prev_mask, next_mask, cc, g_val, h_val, f_val) in enumerate(best_goal[1], start=1):
        new_mask = next_mask & ~prev_mask
        steps.append(
            SearchStep(
                step_number=idx,
                course=cc.course,
                g_cost=round(g_val, 4),
                h_cost=round(h_val, 4),
                f_cost=round(f_val, 4),
                step_cost=round(cc.step_cost, 4),
                newly_acquired=problem.decode_mask(new_mask),
                cumulative_skills=problem.decode_mask(next_mask),
            )
        )

    return _finalize_result(
        algo_name,
        mode,
        role_id,
        True,
        steps,
        nodes_expanded,
        nodes_generated,
        start_time,
        trace,
    )
