from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import random


# ---------------------------
# Data models
# ---------------------------

TOPICS = ["Functions", "Inequalities", "Geometry", "Word problems"]


@dataclass
class Student:
    student_id: str
    performance: int                 # 50..95
    difficulty_topic: str
    target_topic: str
    preferences: List[str] = field(default_factory=list)   # teacher ids ranked best->worst


@dataclass
class Teacher:
    teacher_id: str
    expertise: str
    capacity: int
    assigned_students: List[str] = field(default_factory=list)
    rank: Dict[str, int] = field(default_factory=dict)     # student_id -> rank (0 best)


# ---------------------------
# Synthetic data
# ---------------------------

def generate_random_students(n: int = 100, seed: int = 42) -> Dict[str, Student]:
    rng = random.Random(seed)
    students: Dict[str, Student] = {}
    for i in range(1, n + 1):
        sid = f"S{i:03d}"
        students[sid] = Student(
            student_id=sid,
            performance=rng.randint(50, 95),
            difficulty_topic=rng.choice(TOPICS),
            target_topic=rng.choice(TOPICS),
        )
    return students


def generate_default_teachers() -> Dict[str, Teacher]:
    # Base capacities; app will scale by capacity_multiplier
    return {
        "T1": Teacher("T1", "Inequalities", 6),
        "T2": Teacher("T2", "Functions", 6),
        "T3": Teacher("T3", "Geometry", 4),
        "T4": Teacher("T4", "Word problems", 4),
    }


# ---------------------------
# Preference generation
# ---------------------------

def generate_student_preferences(
    students: Dict[str, Student],
    teachers: Dict[str, Teacher],
    seed: int = 42,
    w_target: float = 2.0,
    w_diff: float = 1.0,
    w_need: float = 0.5,
    noise_sigma: float = 0.15,
) -> None:
    """
    Students rank teachers by a score. We add noise to avoid everyone having the same ranking.
    Higher score => higher preference.
    """
    rng = random.Random(seed)
    teacher_ids = list(teachers.keys())

    def noisy(x: float) -> float:
        if noise_sigma <= 0:
            return x
        return x + rng.gauss(0.0, noise_sigma)

    for s in students.values():
        def teacher_score(tid: str) -> float:
            t = teachers[tid]
            score = 0.0
            score += w_target * (1.0 if s.target_topic == t.expertise else 0.0)
            score += w_diff * (1.0 if s.difficulty_topic == t.expertise else 0.0)
            # "need": weaker students care more (so lower performance => slightly higher score)
            score += w_need * ((100 - s.performance) / 100.0)
            return noisy(score)

        s.preferences = sorted(teacher_ids, key=teacher_score, reverse=True)


def generate_teacher_preferences(
    students: Dict[str, Student],
    teachers: Dict[str, Teacher],
    seed: int = 42,
    w_topic: float = 2.0,
    w_diff: float = 0.5,
    w_perf: float = 1.0,
    noise_sigma: float = 0.10,
) -> None:
    """
    Teachers rank students (0 best). Higher score => higher preference.
    """
    rng = random.Random(seed)

    def noisy(x: float) -> float:
        if noise_sigma <= 0:
            return x
        return x + rng.gauss(0.0, noise_sigma)

    for t in teachers.values():
        def student_score(s: Student) -> float:
            score = 0.0
            score += w_topic * (1.0 if s.target_topic == t.expertise else 0.0)
            score += w_diff * (1.0 if s.difficulty_topic == t.expertise else 0.0)
            score += w_perf * (s.performance / 100.0)
            return noisy(score)

        ranked = sorted(students.values(), key=student_score, reverse=True)
        t.rank = {s.student_id: i for i, s in enumerate(ranked)}


# ---------------------------
# Algorithms
# ---------------------------

def gale_shapley_student_proposing(
    students: Dict[str, Student],
    teachers: Dict[str, Teacher],
) -> Dict[str, str]:
    """
    Many-to-one Gale–Shapley (student-proposing) with teacher capacities.
    Returns matching: student_id -> teacher_id.
    Stability is with respect to the provided preferences.
    """
    for t in teachers.values():
        t.assigned_students = []

    free_students = list(students.keys())
    proposals = {sid: 0 for sid in students.keys()}
    matching: Dict[str, str] = {}

    def teacher_prefers(t: Teacher, s_new: str, s_old: str) -> bool:
        # smaller rank index = more preferred
        return t.rank.get(s_new, 10**9) < t.rank.get(s_old, 10**9)

    def teacher_worst(t: Teacher) -> str:
        # worst among currently assigned = max rank index
        return max(t.assigned_students, key=lambda sid: t.rank.get(sid, 10**9))

    while free_students:
        sid = free_students.pop(0)
        prefs = students[sid].preferences

        if proposals[sid] >= len(prefs):
            continue  # no more options => remain unmatched

        tid = prefs[proposals[sid]]
        proposals[sid] += 1
        t = teachers[tid]

        if len(t.assigned_students) < t.capacity:
            t.assigned_students.append(sid)
            matching[sid] = tid
        else:
            worst_sid = teacher_worst(t)
            if teacher_prefers(t, sid, worst_sid):
                t.assigned_students.remove(worst_sid)
                matching.pop(worst_sid, None)
                free_students.append(worst_sid)

                t.assigned_students.append(sid)
                matching[sid] = tid
            else:
                free_students.append(sid)

    return matching


def greedy_matching(
    students: Dict[str, Student],
    teachers: Dict[str, Teacher],
    ordering: str = "performance_desc",
) -> Dict[str, str]:
    """
    Baseline greedy: iterate students in an order, assign to first teacher with available capacity.
    Not guaranteed stable.
    """
    for t in teachers.values():
        t.assigned_students = []

    if ordering == "performance_asc":
        ordered = sorted(students.values(), key=lambda s: s.performance)
    else:
        ordered = sorted(students.values(), key=lambda s: s.performance, reverse=True)

    matching: Dict[str, str] = {}
    for s in ordered:
        for tid in s.preferences:
            t = teachers[tid]
            if len(t.assigned_students) < t.capacity:
                t.assigned_students.append(s.student_id)
                matching[s.student_id] = tid
                break
    return matching


# ---------------------------
# Metrics
# ---------------------------

def compute_preference_ranks(
    matching: Dict[str, str],
    students: Dict[str, Student],
) -> Dict[str, Optional[int]]:
    """
    Rank is 1..k (1 = best). Only for matched students present in matching.
    """
    ranks: Dict[str, Optional[int]] = {}
    for sid, tid in matching.items():
        prefs = students[sid].preferences
        ranks[sid] = (prefs.index(tid) + 1) if tid in prefs else None
    return ranks


def avg_rank_matched_only(ranks: Dict[str, Optional[int]]) -> Optional[float]:
    vals = [r for r in ranks.values() if r is not None]
    return (sum(vals) / len(vals)) if vals else None


def avg_rank_with_unmatched_penalty(
    matching: Dict[str, str],
    students: Dict[str, Student],
    penalty_rank: Optional[int] = None,
) -> float:
    """
    Overall average rank where unmatched students are penalized.
    Default penalty = (num_teachers + 1).
    """
    m = len(next(iter(students.values())).preferences) if students else 4
    if penalty_rank is None:
        penalty_rank = m + 1

    total = 0.0
    for s in students.values():
        if s.student_id in matching:
            total += (s.preferences.index(matching[s.student_id]) + 1)
        else:
            total += penalty_rank
    return total / max(1, len(students))


def count_blocking_pairs(
    matching: Dict[str, str],
    students: Dict[str, Student],
    teachers: Dict[str, Teacher],
) -> int:
    """
    Blocking pair (s, t) exists if:
    - student s prefers t over their assigned teacher (or is unmatched), AND
    - teacher t either has free capacity OR prefers s over its current worst assigned.
    """
    # inverse: teacher -> set of assigned
    assigned_by_teacher = {tid: set(t.assigned_students) for tid, t in teachers.items()}

    def student_prefers_teacher(s: Student, t_new: str, t_cur: Optional[str]) -> bool:
        if t_cur is None:
            return True
        return s.preferences.index(t_new) < s.preferences.index(t_cur)

    def teacher_can_improve(t: Teacher, sid: str) -> bool:
        assigned = assigned_by_teacher[t.teacher_id]
        if len(assigned) < t.capacity:
            return True
        worst = max(assigned, key=lambda x: t.rank.get(x, 10**9))
        return t.rank.get(sid, 10**9) < t.rank.get(worst, 10**9)

    blocking = 0
    for sid, s in students.items():
        cur_tid = matching.get(sid)  # may be None
        for tid in s.preferences:
            if tid == cur_tid:
                break  # below current choice => not preferred
            t = teachers[tid]
            if student_prefers_teacher(s, tid, cur_tid) and teacher_can_improve(t, sid):
                blocking += 1
    return blocking
