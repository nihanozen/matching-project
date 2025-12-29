from __future__ import annotations

import streamlit as st
import pandas as pd

from matching_system import (
    generate_random_students,
    generate_default_teachers,
    generate_student_preferences,
    generate_teacher_preferences,
    gale_shapley_student_proposing,
    greedy_matching,
    compute_preference_ranks,
    avg_rank_matched_only,
    avg_rank_with_unmatched_penalty,
    count_blocking_pairs,
)


# ---------------------------
# Scenarios (clean + academic)
# ---------------------------

SCENARIOS = {
    "A) Clean / Structured (strong topic signal, low noise)": dict(
        student=dict(w_target=3.0, w_diff=1.5, w_need=0.2, noise_sigma=0.03),
        teacher=dict(w_topic=2.5, w_diff=0.8, w_perf=1.0, noise_sigma=0.03),
    ),
    "B) Noisy / Realistic (heterogeneous preferences)": dict(
        student=dict(w_target=1.6, w_diff=0.9, w_need=0.6, noise_sigma=0.25),
        teacher=dict(w_topic=1.8, w_diff=0.6, w_perf=1.0, noise_sigma=0.20),
    ),
    "C) Performance-driven (advisors prioritize high performance)": dict(
        student=dict(w_target=1.8, w_diff=0.8, w_need=0.4, noise_sigma=0.15),
        teacher=dict(w_topic=1.2, w_diff=0.4, w_perf=2.0, noise_sigma=0.10),
    ),
}


def build_teacher_usage(teachers):
    rows = []
    for t_id, t in teachers.items():
        rows.append(
            {
                "Teacher": t_id,
                "Expertise": t.expertise,
                "Capacity": t.capacity,
                "Assigned": len(t.assigned_students),
            }
        )
    return pd.DataFrame(rows)


def build_rank_distribution(ranks_dict):
    counts = {}
    for r in ranks_dict.values():
        if r is None:
            continue
        counts[r] = counts.get(r, 0) + 1
    rows = [{"Rank": r, "Students": c} for r, c in sorted(counts.items())]
    return pd.DataFrame(rows)


def run_simulation(num_students: int, seed: int, capacity_multiplier: int, scenario_name: str):
    students = generate_random_students(n=num_students, seed=seed)

    # Create two separate teacher copies for fair comparison
    teachers_gs = generate_default_teachers()
    teachers_gr = generate_default_teachers()

    # Apply capacity scaling
    for t in teachers_gs.values():
        t.capacity *= capacity_multiplier
    for t in teachers_gr.values():
        t.capacity *= capacity_multiplier

    params = SCENARIOS[scenario_name]

    # --- GS (Two-sided stable) ---
    generate_student_preferences(students, teachers_gs, seed=seed, **params["student"])
    generate_teacher_preferences(students, teachers_gs, seed=seed, **params["teacher"])
    gs_matching = gale_shapley_student_proposing(students, teachers_gs)

    gs_ranks = compute_preference_ranks(gs_matching, students)
    gs_avg_matched = avg_rank_matched_only(gs_ranks)
    gs_avg_overall = avg_rank_with_unmatched_penalty(gs_matching, students, penalty_rank=len(teachers_gs) + 1)
    gs_blocking = count_blocking_pairs(gs_matching, students, teachers_gs)

    # --- Greedy (baseline) ---
    generate_student_preferences(students, teachers_gr, seed=seed, **params["student"])
    generate_teacher_preferences(students, teachers_gr, seed=seed, **params["teacher"])
    gr_matching = greedy_matching(students, teachers_gr, ordering="performance_desc")

    gr_ranks = compute_preference_ranks(gr_matching, students)
    gr_avg_matched = avg_rank_matched_only(gr_ranks)
    gr_avg_overall = avg_rank_with_unmatched_penalty(gr_matching, students, penalty_rank=len(teachers_gr) + 1)
    gr_blocking = count_blocking_pairs(gr_matching, students, teachers_gr)

    total_capacity = sum(t.capacity for t in teachers_gs.values())

    return dict(
        students=students,
        teachers_gs=teachers_gs,
        teachers_gr=teachers_gr,
        gs_matching=gs_matching,
        gr_matching=gr_matching,
        gs_ranks=gs_ranks,
        gr_ranks=gr_ranks,
        gs_avg_matched=gs_avg_matched,
        gr_avg_matched=gr_avg_matched,
        gs_avg_overall=gs_avg_overall,
        gr_avg_overall=gr_avg_overall,
        gs_blocking=gs_blocking,
        gr_blocking=gr_blocking,
        total_capacity=total_capacity,
    )


def main():
    st.set_page_config(page_title="Stable Matching (Student–Advisor)", layout="wide")
    st.title("Stable Matching (Student–Advisor)")

    if "results" not in st.session_state:
        st.session_state["results"] = None

    c1, c2 = st.columns([2, 1])
    with c1:
        num_students = st.slider("Number of students", 20, 2000, 300, 10)
        scenario_name = st.selectbox("Scenario", list(SCENARIOS.keys()), index=1)
        advisor_view = st.selectbox("Advisor (preference + assignment view)", ["T1", "T2", "T3", "T4"], index=0)
    with c2:
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
        capacity_multiplier = st.slider("Capacity multiplier", 1, 50, 10, 1)

        run = st.button("Run simulation", use_container_width=True)

    with st.expander("Scenario configuration (advanced)"):
        st.json(SCENARIOS[scenario_name])

    if run:
        st.session_state["results"] = run_simulation(
            num_students=num_students,
            seed=seed,
            capacity_multiplier=capacity_multiplier,
            scenario_name=scenario_name,
        )

    results = st.session_state["results"]
    if results is None:
        st.info("Run simulation to see results.")
        return

    # ---------------------------
    # Summary
    # ---------------------------

    st.subheader("Summary")
    st.write(f"Total advisor capacity: **{results['total_capacity']}**")

    left, right = st.columns(2)

    matched_gs = len(results["gs_matching"])
    matched_gr = len(results["gr_matching"])
    unmatched_gs = max(0, num_students - matched_gs)
    unmatched_gr = max(0, num_students - matched_gr)

    with left:
        st.markdown("## Gale–Shapley (Two-sided, Stable)")
        st.write(f"Matched students: **{matched_gs}**")
        st.write(f"Unmatched students: **{unmatched_gs}**")
        st.write(f"Blocking pairs: **{results['gs_blocking']}**")
        if results["gs_avg_matched"] is not None:
            st.write(f"Avg rank (matched only): **{results['gs_avg_matched']:.2f}**")
        st.write(f"Avg rank (overall, unmatched penalized): **{results['gs_avg_overall']:.2f}**")

    with right:
        st.markdown("## Greedy (Baseline, Not Guaranteed Stable)")
        st.write(f"Matched students: **{matched_gr}**")
        st.write(f"Unmatched students: **{unmatched_gr}**")
        st.write(f"Blocking pairs: **{results['gr_blocking']}**")
        if results["gr_avg_matched"] is not None:
            st.write(f"Avg rank (matched only): **{results['gr_avg_matched']:.2f}**")
        st.write(f"Avg rank (overall, unmatched penalized): **{results['gr_avg_overall']:.2f}**")

    # ---------------------------
    # Preference rank distribution
    # ---------------------------

    st.subheader("Preference rank distribution (matched only)")
    gs_rank_df = build_rank_distribution(results["gs_ranks"])
    gr_rank_df = build_rank_distribution(results["gr_ranks"])

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Gale–Shapley**")
        st.dataframe(gs_rank_df, use_container_width=True)
        if not gs_rank_df.empty:
            st.bar_chart(gs_rank_df.set_index("Rank"))

    with d2:
        st.markdown("**Greedy**")
        st.dataframe(gr_rank_df, use_container_width=True)
        if not gr_rank_df.empty:
            st.bar_chart(gr_rank_df.set_index("Rank"))

    # ---------------------------
    # Capacity utilization
    # ---------------------------

    st.subheader("Advisor capacity utilization")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Gale–Shapley assignments**")
        st.dataframe(build_teacher_usage(results["teachers_gs"]), use_container_width=True)
    with t2:
        st.markdown("**Greedy assignments**")
        st.dataframe(build_teacher_usage(results["teachers_gr"]), use_container_width=True)

    # ---------------------------
    # Advisor drill-down (GS)
    # ---------------------------

    with st.expander("Show advisor top preferences and assignments (Gale–Shapley)"):
        t = results["teachers_gs"][advisor_view]

        st.markdown("**Top-10 preferred students (by advisor)**")
        top10 = sorted(t.rank.items(), key=lambda kv: kv[1])[:10]
        st.dataframe(pd.DataFrame(top10, columns=["Student", "Preference Rank (0=best)"]), use_container_width=True)

        st.markdown("**Assigned students (final matching outcome)**")
        if t.assigned_students:
            st.dataframe(pd.DataFrame(t.assigned_students, columns=["Assigned Student"]), use_container_width=True)
        else:
            st.write("No students assigned to this advisor.")


if __name__ == "__main__":
    main()
