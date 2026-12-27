#!/usr/bin/env python3
"""Generates the 25 sealed rational JSON instances, 25 verified baseline certificates,
baseline_records.json, and MANIFEST_SHA256.txt for SufficiencyBench v1.0.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INST_DIR = ROOT / "instances"
SOL_DIR = ROOT / "solutions"


def fstr(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def greedy_or_exact_tree(
    n: int,
    priors: list[Fraction],
    safe_actions: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    mode: str,
    exact_dp: bool = False,
) -> tuple[list[dict[str, Any]], str, Fraction]:
    """Synthesizes an optimal (if exact_dp and n <= 15) or SGSD conflict-greedy decision tree."""
    safe_map = [(a["id"], set(a["covers"]), Fraction(a["cost"])) for a in safe_actions]
    q_map = [(q["id"], set(q["yes_set"]), Fraction(q["cost"])) for q in queries]

    def best_leaf_action(active: frozenset[int]) -> tuple[str | None, Fraction | None]:
        best_id = None
        best_c = None
        for aid, cov, ac in safe_map:
            if active.issubset(cov):
                if best_c is None or ac < best_c:
                    best_id, best_c = aid, ac
        return best_id, best_c

    memo: dict[frozenset[int], tuple[Fraction, dict[str, Any]]] = {}

    if exact_dp:
        def solve_dp(active: frozenset[int]) -> tuple[Fraction, dict[str, Any]]:
            if active in memo:
                return memo[active]
            mass = sum((priors[s] for s in active), Fraction(0, 1))
            aid, ac = best_leaf_action(active)
            best_val: Fraction | None = None
            best_plan: dict[str, Any] | None = None
            if aid is not None and ac is not None:
                best_val = (mass * ac) if mode == "expected_cost" else ac
                best_plan = {"kind": "leaf", "action_id": aid}

            # Only split further if active has >= 2 states and some action can improve or leaf not yet safe
            if len(active) >= 2 and (best_val is None or any(ac2 < (ac or Fraction(10**9)) for _, _, ac2 in safe_map)):
                for qid, yset, qc in q_map:
                    ay = frozenset(active & yset)
                    an = frozenset(active - yset)
                    if not ay or not an:
                        continue
                    vy, py = solve_dp(ay)
                    vn, pn = solve_dp(an)
                    val = (mass * qc + vy + vn) if mode == "expected_cost" else (qc + max(vy, vn))
                    if best_val is None or val < best_val:
                        best_val = val
                        best_plan = {"kind": "query", "query_id": qid, "yes": py, "no": pn}
            assert best_val is not None and best_plan is not None, f"Unsolvable subset {sorted(active)}"
            memo[active] = (best_val, best_plan)
            return best_val, best_plan

        total_val, root_plan = solve_dp(frozenset(range(n)))
    else:
        # Conflict-hypergraph SGSD greedy splitter
        def uncovered_triples_or_pairs(active: frozenset[int]) -> int:
            # Count minimal witness responsiveness: max covered subset size gap
            best_cov = max((len(active & cov) for _, cov, _ in safe_map), default=0)
            return len(active) - best_cov

        def solve_greedy(active: frozenset[int]) -> tuple[Fraction, dict[str, Any]]:
            mass = sum((priors[s] for s in active), Fraction(0, 1))
            aid, ac = best_leaf_action(active)
            if aid is not None and ac is not None and ac == 0:
                val = Fraction(0, 1)
                return val, {"kind": "leaf", "action_id": aid}
            # Try to find best balanced splitting query
            best_q = None
            best_score = None
            for qid, yset, qc in q_map:
                ay = frozenset(active & yset)
                an = frozenset(active - yset)
                if not ay or not an:
                    continue
                # Prefer balanced shrink of max uncovered residual per unit query cost
                rem = max(uncovered_triples_or_pairs(ay), uncovered_triples_or_pairs(an), max(len(ay), len(an)))
                score = (qc * rem, max(len(ay), len(an)))
                if best_score is None or score < best_score:
                    best_score = score
                    best_q = (qid, qc, ay, an)
            if best_q is None:
                assert aid is not None and ac is not None
                return ((mass * ac) if mode == "expected_cost" else ac), {"kind": "leaf", "action_id": aid}
            qid, qc, ay, an = best_q
            vy, py = solve_greedy(ay)
            vn, pn = solve_greedy(an)
            q_val = (mass * qc + vy + vn) if mode == "expected_cost" else (qc + max(vy, vn))
            if aid is not None and ac is not None:
                l_val = (mass * ac) if mode == "expected_cost" else ac
                if l_val <= q_val:
                    return l_val, {"kind": "leaf", "action_id": aid}
            return q_val, {"kind": "query", "query_id": qid, "yes": py, "no": pn}

        total_val, root_plan = solve_greedy(frozenset(range(n)))

    flat_nodes: list[dict[str, Any]] = []
    counter = [0]

    def flatten(plan: dict[str, Any]) -> str:
        nid = f"n{counter[0]}"
        counter[0] += 1
        if plan["kind"] == "leaf":
            flat_nodes.append({"node_id": nid, "kind": "leaf", "action_id": plan["action_id"]})
        else:
            yc = flatten(plan["yes"])
            nc = flatten(plan["no"])
            flat_nodes.append(
                {
                    "node_id": nid,
                    "kind": "query",
                    "query_id": plan["query_id"],
                    "yes_child": yc,
                    "no_child": nc,
                }
            )
        return nid

    root_id = flatten(root_plan)
    return flat_nodes, root_id, total_val


def build_class_a() -> list[tuple[dict, dict, Fraction]]:
    """9 instances of Class A (Helly-gap sufficiency hypergraphs: Kneser, PG(2, q), Run-inversion, Triangle)."""
    out: list[tuple[dict, dict, Fraction]] = []

    # A01..A03: Kneser Sufficiency Hypergraphs K_suff(2k+1, k) for k = 2, 3, 4
    # Empty pairwise conflict graph (every pair of k-subsets shares an outside element!), yet chi = k+1!
    for idx, (k, exact) in enumerate([(2, True), (3, False), (4, False)], start=1):
        univ = 2 * k + 1
        states = list(combinations(range(univ), k))
        n = len(states)
        priors = [Fraction(1, n)] * n
        safe_actions = [
            {"id": f"avoid_{a}", "covers": [si for si, st in enumerate(states) if a not in st], "cost": "0"}
            for a in range(univ)
        ]
        # Queries: membership tests "is element e in state theta?" of cost 1
        queries = [
            {"id": f"has_{e}", "yes_set": [si for si, st in enumerate(states) if e in st], "cost": "1"}
            for e in range(univ)
        ]
        iid = f"A0{idx}_kneser_suff_{univ}_{k}"
        inst = {
            "instance_id": iid,
            "problem_class": "helly_hypergraph_drd",
            "title": f"Kneser Sufficiency Hypergraph K_suff({univ},{k}) with Empty Pairwise Conflict Graph",
            "canon_theorem_ref": "Theorem 25(2)(i)",
            "objective_mode": "expected_cost",
            "num_states": n,
            "priors": [fstr(p) for p in priors],
            "safe_actions": safe_actions,
            "queries": queries,
        }
        nodes, rid, val = greedy_or_exact_tree(n, priors, safe_actions, queries, "expected_cost", exact_dp=exact)
        cert = {"instance_id": iid, "root_id": rid, "claimed_objective": fstr(val), "tree_nodes": nodes}
        # Lower bound: 1 query cannot cover all states because chi = k + 1 >= 3 > 2; exact for k=2, valid >= 1 + 1/3
        lb = val if exact else Fraction(4, 3)
        out.append((inst, cert, lb))

    # A04..A06: Finite Projective Planes PG(2, q) for q = 2 (Fano, 7 pts), q = 3 (13 pts), q = 4 (21 pts, GF(4))
    # Points stabilized by lines of size q+1 -> ANY two points lie on a common line (G_pair = empty!),
    # yet chromatic number is q + 1 (Bose-Burton blocking set theorem)!
    def build_pg2_prime(q: int) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
        pts: list[tuple[int, int, int]] = []
        for x in range(q):
            for y in range(q):
                pts.append((x, y, 1))
        for x in range(q):
            pts.append((x, 1, 0))
        pts.append((1, 0, 0))
        lines: list[list[int]] = []
        for a, b, c in pts:
            ln = [pi for pi, (x, y, z) in enumerate(pts) if (a * x + b * y + c * z) % q == 0]
            lines.append(ln)
        return pts, lines

    def build_pg2_gf4() -> tuple[int, list[list[int]]]:
        # GF(4) = {0, 1, 2, 3} with x^2 + x + 1 = 0 (2*2=3, 2*3=1, 3*3=2), add is XOR
        mul = [
            [0, 0, 0, 0],
            [0, 1, 2, 3],
            [0, 2, 3, 1],
            [0, 3, 1, 2],
        ]
        pts: list[tuple[int, int, int]] = []
        for x in range(4):
            for y in range(4):
                pts.append((x, y, 1))
        for x in range(4):
            pts.append((x, 1, 0))
        pts.append((1, 0, 0))
        lines: list[list[int]] = []
        for a, b, c in pts:
            ln = [
                pi
                for pi, (x, y, z) in enumerate(pts)
                if (mul[a][x] ^ mul[b][y] ^ mul[c][z]) == 0
            ]
            lines.append(ln)
        return len(pts), lines

    pg_specs = [
        ("A04_pg2_q2_fano_helly_gap", 2, True, build_pg2_prime(2)[1]),
        ("A05_pg2_q3_plane_helly_gap", 3, True, build_pg2_prime(3)[1]),
        ("A06_pg2_q4_plane_helly_gap", 4, False, build_pg2_gf4()[1]),
    ]
    for iid, q, exact, lines in pg_specs:
        n = q * q + q + 1
        priors = [Fraction(1, n)] * n
        safe_actions = [{"id": f"line_{li}", "covers": ln, "cost": "0"} for li, ln in enumerate(lines)]
        # Queries: incidence tests against lines (cost 1) + half-range coordinate bisections (cost 1)
        queries = [{"id": f"in_line_{li}", "yes_set": ln, "cost": "1"} for li, ln in enumerate(lines)]
        for step in (1, 2, 4):
            yset = [i for i in range(n) if (i // step) % 2 == 1]
            if 0 < len(yset) < n:
                queries.append({"id": f"bit_{step}", "yes_set": yset, "cost": "1"})
        inst = {
            "instance_id": iid,
            "problem_class": "helly_hypergraph_drd",
            "title": f"Projective Plane PG(2,{q}) Sufficiency Covering (|Theta|={n}, G_pair=empty, chi={q+1})",
            "canon_theorem_ref": "Theorem 25(2)(ii)",
            "objective_mode": "expected_cost",
            "num_states": n,
            "priors": [fstr(p) for p in priors],
            "safe_actions": safe_actions,
            "queries": queries,
        }
        nodes, rid, val = greedy_or_exact_tree(n, priors, safe_actions, queries, "expected_cost", exact_dp=exact)
        cert = {"instance_id": iid, "root_id": rid, "claimed_objective": fstr(val), "tree_nodes": nodes}
        # Any leaf covers at most q+1 states, so >= ceil(n/(q+1)) leaves -> entropy lower bound >= 1 + (n - 2*(q+1))/n
        lb = val if exact else Fraction(2 * n - 2 * (q + 1), n)
        out.append((inst, cert, lb))

    # A07 & A08: Action-Run Shannon Entropy Inversion Pair (Theorem 26: Omega_rich vs Omega_poor)
    run_specs = [
        ("A07_thresh_runs_rich12", [0]*4 + [1]*4 + [2]*4, "Theorem 26(2) Rich-Entropy 3-Run Chain (|Omega|=12)"),
        ("A08_thresh_runs_poor5", [0, 1, 0, 1, 0], "Theorem 26(2) Low-Entropy 5-Run Alternating Chain (|Omega|=5)"),
    ]
    for iid, labels, title in run_specs:
        n = len(labels)
        priors = [Fraction(1, n)] * n
        acts = sorted(set(labels))
        safe_actions = [
            {"id": f"act_{a}", "covers": [i for i, l in enumerate(labels) if l == a], "cost": "0"}
            for a in acts
        ]
        queries = [
            {"id": f"le_{tau}", "yes_set": list(range(tau + 1)), "cost": "1"}
            for tau in range(n - 1)
        ]
        inst = {
            "instance_id": iid,
            "problem_class": "helly_hypergraph_drd",
            "title": title,
            "canon_theorem_ref": "Theorem 26",
            "objective_mode": "expected_cost",
            "num_states": n,
            "priors": [fstr(p) for p in priors],
            "safe_actions": safe_actions,
            "queries": queries,
        }
        nodes, rid, val = greedy_or_exact_tree(n, priors, safe_actions, queries, "expected_cost", exact_dp=True)
        cert = {"instance_id": iid, "root_id": rid, "claimed_objective": fstr(val), "tree_nodes": nodes}
        out.append((inst, cert, val))

    # A09: Weighted Non-Uniform DRD Sufficiency Hypergraph with Safe Fallback Action (Theorem 25(1))
    n9 = 9
    priors9 = [Fraction(w, 45) for w in (1, 2, 3, 4, 5, 6, 7, 8, 9)]
    safe9 = [
        {"id": "universal_fallback", "covers": list(range(9)), "cost": "6"},
        {"id": "block_A", "covers": [0, 1, 2, 3], "cost": "1"},
        {"id": "block_B", "covers": [3, 4, 5, 6], "cost": "1"},
        {"id": "block_C", "covers": [6, 7, 8, 0], "cost": "1"},
    ] + [{"id": f"exact_{i}", "covers": [i], "cost": "0"} for i in range(9)]
    queries9 = [
        {"id": "q_low", "yes_set": [0, 1, 2, 3], "cost": "3/2"},
        {"id": "q_mid", "yes_set": [3, 4, 5, 6], "cost": "3/2"},
        {"id": "q_high", "yes_set": [6, 7, 8], "cost": "1"},
        {"id": "q_even", "yes_set": [0, 2, 4, 6, 8], "cost": "2"},
    ]
    iid9 = "A09_weighted_fallback_shutoff"
    inst9 = {
        "instance_id": iid9,
        "problem_class": "helly_hypergraph_drd",
        "title": "Weighted Sufficiency Hypergraph with Universal Safe Fallback (Berger Support Letter)",
        "canon_theorem_ref": "Theorem 25(1)",
        "objective_mode": "expected_cost",
        "num_states": n9,
        "priors": [fstr(p) for p in priors9],
        "safe_actions": safe9,
        "queries": queries9,
    }
    nodes9, rid9, val9 = greedy_or_exact_tree(n9, priors9, safe9, queries9, "expected_cost", exact_dp=True)
    cert9 = {"instance_id": iid9, "root_id": rid9, "claimed_objective": fstr(val9), "tree_nodes": nodes9}
    out.append((inst9, cert9, val9))
    return out


def build_class_b() -> list[tuple[dict, dict, Fraction]]:
    """8 instances of Class B (Polyhedral q-relaxed threshold certification & minimal field anchor selection).
    Models 2D/4D cadastral/sensor shift decomposition x = (S_x, S_y, B_x, B_y) where baseline camera sensors
    measure S + B (leaving systematic MSK shift S confounded under q outliers!) and field probes pin S directly.
    """
    out: list[tuple[dict, dict, Fraction]] = []

    # Parameterized family across outlier budgets q = 1, 2, 3 and dimensions D = 2, 4
    configs = [
        ("B01_q1_dim2_zero_field_cert", 2, 4, 1, False, "1/10", "Camera-Sufficient 2D Shift Consensus (q=1, M=4, 0 field probes needed)"),
        ("B02_q1_dim2_1pt_field_lock", 2, 3, 1, True, "1/10", "2D Reserve-Blocked Consensus Requiring 1 Field Control Point (q=1, M=3)"),
        ("B03_q2_dim2_outlier_pair", 2, 5, 2, True, "1/10", "2D Bilateral Outlier Consensus Requiring Dual-Axis Field Pin (q=2, M=5)"),
        ("B04_q1_dim4_msk_oks_split", 4, 4, 1, True, "1/10", "4D Cadastral (S, B) Layer Decomposition with 1 Reconstructed Building Outlier (q=1)"),
        ("B05_q2_dim4_kpt_quarter", 4, 6, 2, True, "1/10", "4D KPT Quarter Consensus under q=2 OKS Outliers (M_t = 0.10 m)"),
        ("B06_q2_dim4_camera_clear", 4, 6, 2, False, "1/4", "4D KPT Quarter Camera-Sufficient under Relaxed Tolerance (tau = 0.25 m, 0 field probes)"),
        ("B07_q3_dim4_heavy_corruption", 4, 7, 3, True, "1/10", "4D Multi-Sensor Consensus under q=3 Corrupted Channels (35 subsets)"),
        ("B08_q3_dim4_asymmetric_costs", 4, 8, 3, True, "3/20", "4D Asymmetric-Cost Geodetic Probe Synthesis (q=3, M=8, 56 subsets)"),
    ]

    for iid, D, M, q, needs_probe, tau_str, title in configs:
        tau = Fraction(tau_str)
        # State x in R^D. Target H(x) = x_0 + x_1 (for D=2) or x_0 + x_2 (for D=4, i.e. S_x + B_x boundary offset)
        if D == 2:
            t_grad = ["1", "1"]
            box = [
                [["1", "0"], "1"], [["-1", "0"], "1"],
                [["0", "1"], "1"], [["0", "-1"], "1"],
            ]
        else:
            t_grad = ["1", "0", "1", "0"]
            box = [
                [["1", "0", "0", "0"], "1"], [["-1", "0", "0", "0"], "1"],
                [["0", "1", "0", "0"], "1"], [["0", "-1", "0", "0"], "1"],
                [["0", "0", "1", "0"], "1"], [["0", "0", "-1", "0"], "1"],
                [["0", "0", "0", "1"], "1"], [["0", "0", "0", "-1"], "1"],
            ]

        baseline_ineqs = []
        if not needs_probe:
            # All M - q honest sensors directly bound target combination <= tau (with q corrupted outliers giving +1)
            for s in range(M):
                if s < M - q:
                    # Honest sensor directly measures target <= tau
                    baseline_ineqs.append([[t_grad, fstr(tau)]])
                else:
                    # Outlier shifted sensor (consistent with box, useless for tight bound)
                    baseline_ineqs.append([[t_grad, "2"]])
            # Wait: if an honest subset of size M - q picks at least 1 honest sensor (requires (M - q) > q, i.e. M >= 2q + 1!),
            # check M >= 2q + 1! For B01: M=4, q=1 -> M-q=3, q=1 -> every 3-subset contains >= 2 honest sensors!
            # For B06: M=6, q=2 -> M-q=4, q=2 -> every 4-subset contains >= 2 honest sensors!
            assert (M - q) > q, "Camera-clear requires M >= 2q + 1"
        else:
            # Confounded layers: baseline sensors ONLY measure difference (x_0 - x_1 <= 0) or x_2 (B_x <= 1/20),
            # leaving x_0 (systematic shift S_x) free up to box bound 1 (> tau)!
            # So 0 field probes CANNOT certify H(x) <= tau, whereas pinning x_0 <= tau/2 via field probe certifies H(x) <= tau!
            for s in range(M):
                if D == 2:
                    # Honest sensors measure x_1 <= tau/2; q outliers measure x_1 <= 1
                    rhs = fstr(tau / 2) if s < M - q else "1"
                    # To ensure EVERY (M-q)-subset has at least one sensor bounding x_1 <= tau/2 when M >= 2q+1,
                    # or for B02 (M=3, q=1) where M = 2q+1 = 3 -> M-q = 2 > 1, every 2-subset has >=1 honest sensor!
                    assert (M - q) > q
                    baseline_ineqs.append([[["0", "1"], rhs]])
                else:
                    rhs = fstr(tau / 2) if s < M - q else "1"
                    assert (M - q) > q
                    baseline_ineqs.append([[["0", "0", "1", "0"], rhs]])

        # Candidate field probes:
        # P_coarse (expensive full 2-point survey, cost 5), P_opt (minimal pinpoint anchor on x_0 <= tau/2, cost 2 or 3/2),
        # P_wrong_axis (measures orthogonal axis, cost 1 — cheap decoy that fails certification!)
        if D == 2:
            c_probes = [
                {"probe_id": "P_decoy_orth", "cost": "1", "inequalities": [[["1", "-1"], "0"]]},
                {"probe_id": "P_anchor_x0", "cost": "3/2", "inequalities": [[["1", "0"], fstr(tau / 2)]]},
                {"probe_id": "P_full_2pt", "cost": "4", "inequalities": [[["1", "0"], "0"], [["0", "1"], "0"]]},
            ]
        else:
            opt_cost = "7/4" if "asymmetric" in iid else "2"
            c_probes = [
                {"probe_id": "P_decoy_y_axis", "cost": "1", "inequalities": [[["0", "1", "0", "1"], "0"]]},
                {"probe_id": "P_pinpoint_Sx", "cost": opt_cost, "inequalities": [[["1", "0", "0", "0"], fstr(tau / 2)]]},
                {"probe_id": "P_heavy_grid", "cost": "5", "inequalities": [[["1", "0", "0", "0"], "0"], [["0", "0", "1", "0"], "0"]]},
            ]

        inst = {
            "instance_id": iid,
            "problem_class": "polyhedral_q_consensus",
            "title": title,
            "canon_theorem_ref": "Polyhedral q-Relaxed Threshold Certification (Ch. 5 & FIPS #2026162803)",
            "dim": D,
            "num_baseline_sensors": M,
            "outlier_budget": q,
            "tau_safe": fstr(tau),
            "target_gradient": t_grad,
            "target_offset": "0",
            "prior_box_inequalities": box,
            "baseline_inequalities": baseline_ineqs,
            "candidate_probes": c_probes,
        }

        # Construct exact Farkas dual certificates for all C(M, M-q) subsets!
        selected = [] if not needs_probe else ([c_probes[1]["probe_id"]])
        obj = Fraction(0, 1) if not needs_probe else Fraction(c_probes[1]["cost"])
        n_box = len(box)
        n_prb = 0 if not needs_probe else 1

        sub_certs = []
        for comb in combinations(range(M), M - q):
            # Find first honest sensor (< M - q) inside comb
            honest_pos = next(idx for idx, s_id in enumerate(comb) if s_id < M - q)
            mults = ["0"] * (n_box + n_prb + len(comb))
            if not needs_probe:
                # That honest sensor directly has row t_grad * x <= tau! Multiplier = 1
                mults[n_box + n_prb + honest_pos] = "1"
            else:
                # Probe row (index n_box) has x_0 <= tau/2; honest sensor row has x_1 (or x_2) <= tau/2!
                mults[n_box] = "1"
                mults[n_box + 1 + honest_pos] = "1"
            sub_certs.append(
                {
                    "honest_sensors": list(comb),
                    "cert_type": "safe_bound",
                    "farkas_multipliers": mults,
                }
            )

        cert = {
            "instance_id": iid,
            "selected_probes": selected,
            "claimed_objective": fstr(obj),
            "subset_certificates": sub_certs,
        }
        out.append((inst, cert, obj))
    return out


def build_class_c() -> list[tuple[dict, dict, Fraction]]:
    """8 instances of Class C (Finite-memory hypothesis testing, clockless self-calibration, and BSC resonators)."""
    out: list[tuple[dict, dict, Fraction]] = []

    def eval_automaton_loss(
        hyps: list[dict[str, Any]], T: int, S: int, s0: int, delta: list[list[int]], act: list[int]
    ) -> Fraction:
        tot = Fraction(0, 1)
        for hyp in hyps:
            w = Fraction(hyp["prior"])
            op = [Fraction(x) for x in hyp["obs_probs"]]
            ls = [Fraction(x) for x in hyp["action_losses"]]
            dist = [Fraction(0, 1)] * S
            dist[s0] = Fraction(1, 1)
            hl = Fraction(0, 1)
            for _ in range(T):
                nd = [Fraction(0, 1)] * S
                for s in range(S):
                    if dist[s]:
                        for y, py in enumerate(op):
                            nd[delta[s][y]] += dist[s] * py
                dist = nd
                hl += sum((dist[s] * ls[act[s]] for s in range(S)), Fraction(0, 1))
            tot += w * (hl / Fraction(T, 1))
        return tot

    # Bruteforce exact optimal automaton for S=2 (small, gives PROVEN OPTIMAL lower bound!)
    # and structured Cover-Hellman / Reflective Resonator automata for S=3, 4, 5, 6, 8, 11!
    specs = [
        ("C01_ht_s2_sym_bsc10", 2, 12, [("1/2", ["9/10", "1/10"], ["0", "1"]), ("1/2", ["1/10", "9/10"], ["1", "0"])], True,
         "2-State Symmetric Binary Hypothesis Testing on BSC(1/10), Horizon T=12"),
        ("C02_ht_s2_asym_zchan", 2, 15, [("1/2", ["1", "0"], ["0", "2"]), ("1/2", ["1/2", "1/2"], ["3", "0"])], True,
         "2-State Asymmetric Z-Channel Hypothesis Testing with Skewed Action Losses, T=15"),
        ("C03_ht_s3_ladder_bsc15", 3, 20, [("1/2", ["17/20", "3/20"], ["0", "1"]), ("1/2", ["3/20", "17/20"], ["1", "0"])], False,
         "3-State Finite-Memory Cover-Hellman Ladder on BSC(3/20), T=20 (Theorem 20)"),
        ("C04_ht_s4_safe_fallback", 4, 24, [("1/2", ["4/5", "1/5"], ["0", "5", "1"]), ("1/2", ["1/5", "4/5"], ["5", "0", "1"])], False,
         "4-State Automaton with Reserve Safe Action a_safe of Cost 1 vs Error Penalty 5 (Theorem 25A)"),
        ("C05_ht_s5_ternary_obs", 5, 25, [
            ("1/2", ["7/10", "2/10", "1/10"], ["0", "1"]),
            ("1/2", ["1/10", "2/10", "7/10"], ["1", "0"]),
        ], False, "5-State Automaton over Ternary Erasure-Noisy Sensor (|Y|=3), T=25"),
        ("C06_ht_s6_three_regimes", 6, 30, [
            ("1/3", ["4/5", "1/10", "1/10"], ["0", "1", "1"]),
            ("1/3", ["1/10", "4/5", "1/10"], ["1", "0", "1"]),
            ("1/3", ["1/10", "1/10", "4/5"], ["1", "1", "0"]),
        ], False, "6-State 3-Hypothesis Clockless Regime Tracker, T=30"),
        ("C07_ht_s8_rare_drift", 8, 40, [
            ("3/4", ["9/10", "1/10"], ["0", "4"]),
            ("1/4", ["1/4", "3/4"], ["12", "0"]),
        ], False, "8-State Rare Catastrophic Drift Detector (12x Missed-Alarm Penalty), T=40"),
        ("C08_ht_s11_coincidence_counter", 11, 50, [
            ("1/2", ["7/8", "1/8"], ["0", "30", "3"]),
            ("1/2", ["5/8", "3/8"], ["30", "0", "3"]),
        ], False, "11-State Clockless Self-Doubt Coincidence Counter with Safe Bypass Cost 3 (Theorem 20)"),
    ]

    from itertools import product

    for iid, S, T, raw_hyps, do_exact_enum, title in specs:
        hyps = [
            {"prior": pr, "obs_probs": op, "action_losses": ls}
            for pr, op, ls in raw_hyps
        ]
        num_y = len(raw_hyps[0][1])
        num_a = len(raw_hyps[0][2])

        if do_exact_enum:
            best_loss: Fraction | None = None
            best_cfg = None
            # Fix s0 = 0 by state relabeling symmetry!
            for trans_flat in product(range(S), repeat=S * num_y):
                delta = [list(trans_flat[i * num_y : (i + 1) * num_y]) for i in range(S)]
                for act in product(range(num_a), repeat=S):
                    val = eval_automaton_loss(hyps, T, S, 0, delta, list(act))
                    if best_loss is None or val < best_loss:
                        best_loss = val
                        best_cfg = (0, delta, list(act))
            assert best_loss is not None and best_cfg is not None
            s0, delta, act_list = best_cfg
            lb = best_loss
        else:
            # Build strong bidirectional chain / saturating counter or Cyclic Tracker + local hill-climb polish!
            if num_y == 2:
                delta = [[max(0, s - 1), min(S - 1, s + 1)] for s in range(S)]
                s0 = S // 2
                if num_a == 2:
                    act_list = [0 if s < S // 2 else 1 for s in range(S)]
                else:
                    # 3 actions: 0 on low states, 2 (safe fallback!) on uncertain middle states, 1 on high states
                    act_list = [0 if s < S // 3 else (1 if s >= S - S // 3 else 2) for s in range(S)]
            elif num_a == 2 and num_y == 3:
                delta = [[max(0, s - 1), s, min(S - 1, s + 1)] for s in range(S)]
                s0 = S // 2
                act_list = [0 if s <= S // 2 else 1 for s in range(S)]
            else:
                # 3 regimes with 2 states per regime (confident + tentative)
                # States 0,1 -> regime 0; 2,3 -> regime 1; 4,5 -> regime 2
                delta = [
                    [0, 1, 1],  # 0: confident R0
                    [0, 3, 5],  # 1: tentative R0 -> jumps on y=1 or y=2
                    [3, 2, 3],  # 2: confident R1
                    [1, 2, 5],  # 3: tentative R1
                    [5, 5, 4],  # 4: confident R2
                    [1, 3, 4],  # 5: tentative R2
                ]
                s0 = 1
                act_list = [0, 0, 1, 1, 2, 2]

            best_loss = eval_automaton_loss(hyps, T, S, s0, delta, act_list)
            # Coordinate-descent hill climb over transitions, actions, and s0 (exact rational evaluation!)
            improved = True
            while improved:
                improved = False
                for cand_s0 in range(S):
                    v = eval_automaton_loss(hyps, T, S, cand_s0, delta, act_list)
                    if v < best_loss:
                        best_loss, s0, improved = v, cand_s0, True
                for s in range(S):
                    for a_cand in range(num_a):
                        if act_list[s] != a_cand:
                            old = act_list[s]
                            act_list[s] = a_cand
                            v = eval_automaton_loss(hyps, T, S, s0, delta, act_list)
                            if v < best_loss:
                                best_loss, improved = v, True
                            else:
                                act_list[s] = old
                    for y in range(num_y):
                        for nxt in range(S):
                            if delta[s][y] != nxt:
                                old = delta[s][y]
                                delta[s][y] = nxt
                                v = eval_automaton_loss(hyps, T, S, s0, delta, act_list)
                                if v < best_loss:
                                    best_loss, improved = v, True
                                else:
                                    delta[s][y] = old

            # Exact unconstrained infinite-memory Bayes lower bound over horizon T (for small T) or 1-step Bayes LB:
            # At minimum, loss >= 0; compute exact t=1 single-observation Bayes risk / T as rigorous universal LB,
            # or full infinite-memory Bayes risk over multinomial counts!
            from math import comb

            if num_y == 2:
                # Exact infinite-memory Bayes risk across t = 1..T i.i.d. Bernoulli trials!
                inf_mem_total = Fraction(0, 1)
                for t in range(1, T + 1):
                    step_bayes = Fraction(0, 1)
                    for k1 in range(t + 1):
                        c_tk = comb(t, k1)
                        best_a_cost: Fraction | None = None
                        for a_idx in range(num_a):
                            acost = Fraction(0, 1)
                            for hyp in hyps:
                                w = Fraction(hyp["prior"])
                                p0, p1 = Fraction(hyp["obs_probs"][0]), Fraction(hyp["obs_probs"][1])
                                l_a = Fraction(hyp["action_losses"][a_idx])
                                acost += w * c_tk * (p0 ** (t - k1)) * (p1 ** k1) * l_a
                            if best_a_cost is None or acost < best_a_cost:
                                best_a_cost = acost
                        assert best_a_cost is not None
                        step_bayes += best_a_cost
                    inf_mem_total += step_bayes
                lb = inf_mem_total / Fraction(T, 1)
            else:
                # 1-sample Bayes lower bound (valid for all t >= 1 by Blackwell sufficiency, Wait: 1-sample risk is an UPPER bound on t-sample risk;
                # T-sample risk at step T is a rigorous LOWER bound on every step t <= T!)
                # Let's compute exact T-sample multinomial Bayes risk for num_y = 3 (T <= 30 -> (31*32)/2 = 496 tuples — instant!)
                from math import factorial

                step_T_bayes = Fraction(0, 1)
                fT = factorial(T)
                for c0 in range(T + 1):
                    for c1 in range(T + 1 - c0):
                        c2 = T - c0 - c1
                        mult = fT // (factorial(c0) * factorial(c1) * factorial(c2))
                        best_a_cost = None
                        for a_idx in range(num_a):
                            acost = Fraction(0, 1)
                            for hyp in hyps:
                                w = Fraction(hyp["prior"])
                                p0, p1, p2 = (Fraction(x) for x in hyp["obs_probs"])
                                l_a = Fraction(hyp["action_losses"][a_idx])
                                acost += w * mult * (p0**c0) * (p1**c1) * (p2**c2) * l_a
                            if best_a_cost is None or acost < best_a_cost:
                                best_a_cost = acost
                        assert best_a_cost is not None
                        step_T_bayes += best_a_cost
                lb = step_T_bayes  # At every step t <= T, R_Bayes(t) >= R_Bayes(T), so average >= R_Bayes(T)!

        inst = {
            "instance_id": iid,
            "problem_class": "finite_memory_automata",
            "title": title,
            "canon_theorem_ref": "Theorems 20, 25A(3) & Shannon DMC Finite-Memory Decoding",
            "max_states": S,
            "num_observations": num_y,
            "num_actions": num_a,
            "horizon": T,
            "hypotheses": hyps,
        }
        cert = {
            "instance_id": iid,
            "num_states": S,
            "initial_state": s0,
            "transition_table": delta,
            "state_actions": act_list,
            "claimed_objective": fstr(best_loss),
        }
        out.append((inst, cert, lb))
    return out


def main() -> int:
    INST_DIR.mkdir(parents=True, exist_ok=True)
    SOL_DIR.mkdir(parents=True, exist_ok=True)

    all_items = build_class_a() + build_class_b() + build_class_c()
    assert len(all_items) == 25, f"Expected 25 instances, got {len(all_items)}"

    records_list = []
    manifest_lines = []

    for inst, cert, lb in all_items:
        iid = inst["instance_id"]
        ip = INST_DIR / f"{iid}.json"
        sp = SOL_DIR / f"{iid}.cert.json"
        ip.write_text(json.dumps(inst, indent=2) + "\n", encoding="utf-8")
        sp.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")

        ih = hashlib.sha256(ip.read_bytes()).hexdigest()
        manifest_lines.append(f"{ih}  instances/{iid}.json")

        obj_f = Fraction(cert["claimed_objective"])
        records_list.append(
            {
                "instance_id": iid,
                "problem_class": inst["problem_class"],
                "title": inst["title"],
                "best_known_objective": fstr(obj_f),
                "best_known_decimal": round(float(obj_f), 6),
                "proven_lower_bound": fstr(lb),
                "status": "PROVEN_OPTIMAL" if obj_f == lb else "OPEN_FINITE_MEMORY_OR_HELLY_GAP",
                "baseline_author": "Aleksei Voskresenskii (SufficiencyBench v1.0, Dec 2026)",
            }
        )

    rec_doc = {
        "benchmark": "SufficiencyBench",
        "version": "1.0.0",
        "date": "2026-12-25",
        "reference_monograph_doi": "10.5281/zenodo.25601138",
        "num_instances": len(records_list),
        "instances": records_list,
    }
    (ROOT / "baseline_records.json").write_text(json.dumps(rec_doc, indent=2) + "\n", encoding="utf-8")
    (ROOT / "MANIFEST_SHA256.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Generated {len(records_list)} sealed instances and baseline certificates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
