from pathlib import Path
import sys

import networkx as nx
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.graph_builder import KnowledgeBase
from core.heuristics import OPTIMIZATION_MODES
from core.search_engine import run_beam_search, run_best_first_search, run_bfs


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase(ROOT / "data" / "processed")


# Uji 1: memastikan graf taksonomi skill bebas siklus (valid DAG) dan jumlah data sesuai.
def test_skill_taxonomy_is_valid_dag(kb: KnowledgeBase) -> None:
    dag = kb.build_skill_dag()
    assert nx.is_directed_acyclic_graph(dag)
    assert len(kb.skill_list) == 31
    assert len(kb.courses) >= 100
    assert len(kb.role_list) == 5


# Uji 2: membuktikan biaya A* selalu sama optimal dengan Dijkstra dan h(n) <= h*(n) di 15 skenario.
@pytest.mark.parametrize("role_id", [
    "data_analyst",
    "data_scientist",
    "ml_ai_engineer",
    "data_cloud_engineer",
    "cyber_security_analyst",
])
@pytest.mark.parametrize("mode", OPTIMIZATION_MODES)
def test_astar_matches_dijkstra_optimality_and_respects_preconditions(
    kb: KnowledgeBase, role_id: str, mode: str
) -> None:
    role = kb.roles[role_id]
    target = set(role.target_skills)
    courses = kb.filter_courses()

    astar = run_best_first_search(kb, set(), target, courses, mode, role_id, use_heuristic=True)
    dijkstra = run_best_first_search(kb, set(), target, courses, mode, role_id, use_heuristic=False)

    assert astar.found is True
    assert dijkstra.found is True
    assert astar.total_cost == pytest.approx(dijkstra.total_cost, rel=1e-5, abs=1e-5)
    assert astar.nodes_expanded <= dijkstra.nodes_expanded

    # Verify strict precondition ordering and admissible heuristic lower bound at every step.
    known: set = set()
    optimal_total = astar.total_cost
    for step in astar.steps:
        assert set(step.course.pre_skills).issubset(known)
        known.update(step.course.add_skills)
        assert set(step.cumulative_skills) == known
        rem_true_cost = optimal_total - step.g_cost
        assert step.h_cost <= rem_true_cost + 2e-4

    assert target.issubset(known)


# Uji 3: memastikan Beam Search dan BFS tetap menghasilkan jalur yang memenuhi semua skill target.
def test_beam_search_and_bfs_validity(kb: KnowledgeBase) -> None:
    role = kb.roles["data_analyst"]
    target = set(role.target_skills)
    courses = kb.filter_courses()

    beam = run_beam_search(kb, set(), target, courses, "fastest", role.id, beam_width=5)
    bfs = run_bfs(kb, set(), target, courses, "fastest", role.id)

    assert beam.found is True
    assert bfs.found is True
    assert target.issubset(set(beam.steps[-1].cumulative_skills))
    assert target.issubset(set(bfs.steps[-1].cumulative_skills))


# Uji 4: skenario tepi saat keahlian awal pengguna sudah mencakup seluruh target profesi.
def test_already_satisfied_edge_case(kb: KnowledgeBase) -> None:
    role = kb.roles["data_analyst"]
    target = set(role.target_skills)
    courses = kb.filter_courses()

    res = run_best_first_search(kb, target, target, courses, "fastest", role.id, use_heuristic=True)
    assert res.found is True
    assert res.already_satisfied is True
    assert len(res.steps) == 0
    assert res.total_cost == 0.0


# Uji 5: skenario tepi saat filter terlalu ketat sehingga sistem wajib menamai bottleneck skill.
def test_infeasible_constraint_detects_bottlenecks(kb: KnowledgeBase) -> None:
    role = kb.roles["ml_ai_engineer"]
    target = set(role.target_skills)
    tight_courses = kb.filter_courses(free_only=True, max_course_hours=10)

    res = run_best_first_search(kb, set(), target, tight_courses, "fastest", role.id, use_heuristic=True)
    assert res.found is False
    assert len(res.bottleneck_skills) > 0


# Uji 6: memastikan batas aman ekspansi BFS menghentikan pencarian tanpa membuat aplikasi hang.
def test_bfs_safety_cap_prevents_hang(kb: KnowledgeBase) -> None:
    role = kb.roles["ml_ai_engineer"]
    target = set(role.target_skills)
    courses = kb.filter_courses()

    bfs_capped = run_bfs(kb, set(), target, courses, "fastest", role.id, max_expansions=5)
    assert bfs_capped.found is False
    assert bfs_capped.terminated_early is True
    assert bfs_capped.nodes_expanded == 5
