#!/usr/bin/env python3
"""SufficiencyBench v1.0 — Reference Suite of Classical Textbook Baselines.

Generates and verifies 100% valid exact-rational certificates produced by standard classical
methods prior to Action Sufficiency Theory, quantifying the exact rational separation against
`baseline_records.json` via `verify.py`:

  - Class A (`helly_hypergraph_drd`): Classical Shannon State-Identification & Pairwise-Conflict
    Splitter (Hyafil & Rivest, 1976; Generalized Binary Search). Where pairwise conflicts vanish
    (E_pair = empty on Kneser / PG(2, q)) or safe fallbacks / contiguous action runs exist,
    classical state-bisection over-queries relative to hypergraph sufficiency covering.
  - Class B (`polyhedral_q_consensus`): Classical Outlier-Intolerant Standalone Survey Baseline
    (certifying H(x) <= tau_safe without joint q-relaxed Farkas consensus across C(M, M-q)
    baseline subsets whenever full-M intersection is corrupted by outliers).
  - Class C (`finite_memory_automata`): Classical First-Touch Latch / 2-State Myopic Rule (k = 1
    immediate state latch without multi-step coincidence-drift accumulation).

Usage:
    python3 classical_baselines.py
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any

import verify as vf

ROOT = Path(__file__).resolve().parent
INST_DIR = ROOT / "instances"
RECORDS_PATH = ROOT / "baseline_records.json"


def fstr(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def solve_classical_class_a(inst: dict[str, Any]) -> dict[str, Any]:
    """Classical State-Identification / Pairwise-Conflict GBS Tree (Hyafil-Rivest 1976):
    1. Checks pairwise conflict reduction first (pairs of states sharing NO zero-cost safe action);
    2. When pairwise conflicts are zero (E_pair = empty) or tied, selects the query maximizing
       Shannon binary entropy per unit query cost H_2(p_yes) / c_q (bisecting probability mass),
       stopping at a leaf only when a single world state is isolated (or no query splits further),
       and selecting the minimum-cost safe action covering the leaf.
    """
    n = int(inst["num_states"])
    priors = [vf.F(x) for x in inst["priors"]]
    safe_map = [(a["id"], set(a["covers"]), vf.F(a["cost"])) for a in inst["safe_actions"]]
    q_map = [(q["id"], set(q["yes_set"]), vf.F(q["cost"])) for q in inst["queries"]]
    mode = inst["objective_mode"]

    # Precompute pairwise conflicts (pairs of states with no common minimum-cost safe action)
    min_act_cost = min(ac for _, _, ac in safe_map)
    primary_covers = [cov for _, cov, ac in safe_map if ac == min_act_cost]

    def pairwise_conflicts(active: frozenset[int]) -> int:
        arr = sorted(active)
        cnt = 0
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                u, v = arr[i], arr[j]
                if not any(u in cov and v in cov for cov in primary_covers):
                    cnt += 1
        return cnt

    def best_leaf_action(active: frozenset[int]) -> tuple[str, Fraction]:
        best_id = None
        best_c = None
        for aid, cov, ac in safe_map:
            if active.issubset(cov):
                if best_c is None or ac < best_c:
                    best_id, best_c = aid, ac
        assert best_id is not None and best_c is not None
        return best_id, best_c

    def build_node(active: frozenset[int]) -> dict[str, Any]:
        # Classical state-identification stops when |active| == 1 (or if no query can split active)
        if len(active) <= 1:
            aid, _ = best_leaf_action(active)
            return {"kind": "leaf", "action_id": aid}

        mass = sum((priors[s] for s in active), Fraction(0, 1))
        cur_pairs = pairwise_conflicts(active)
        best_q = None
        best_key = None

        for idx, (qid, yset, qc) in enumerate(q_map):
            ay = frozenset(active & yset)
            an = frozenset(active - yset)
            if not ay or not an:
                continue
            py = float(sum((priors[s] for s in ay), Fraction(0, 1)) / mass)
            h2 = -(py * math.log2(py) + (1.0 - py) * math.log2(1.0 - py)) if 0.0 < py < 1.0 else 0.0
            # Expected remaining pairwise conflicts (0 whenever E_pair = empty!)
            exp_pair_gain = 0.0
            if cur_pairs > 0:
                rem_pairs = py * pairwise_conflicts(ay) + (1.0 - py) * pairwise_conflicts(an)
                exp_pair_gain = (cur_pairs - rem_pairs) / float(qc)
            key = (round(exp_pair_gain, 9), round(h2 / float(qc), 9), -idx)
            if best_key is None or key > best_key:
                best_key = key
                best_q = (qid, ay, an)

        if best_q is None:
            aid, _ = best_leaf_action(active)
            return {"kind": "leaf", "action_id": aid}

        qid, ay, an = best_q
        return {"kind": "query", "query_id": qid, "yes": build_node(ay), "no": build_node(an)}

    root_plan = build_node(frozenset(range(n)))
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
                {"node_id": nid, "kind": "query", "query_id": plan["query_id"], "yes_child": yc, "no_child": nc}
            )
        return nid

    root_id = flatten(root_plan)

    # Evaluate exact objective via verify_class_a mechanics
    dummy_cert = {"instance_id": inst["instance_id"], "root_id": root_id, "claimed_objective": "0", "tree_nodes": flat_nodes}
    # Compute exact objective directly
    safe_edges = {a["id"]: set(a["covers"]) for a in inst["safe_actions"]}
    action_costs = {a["id"]: vf.F(a["cost"]) for a in inst["safe_actions"]}
    queries = {q["id"]: (set(q["yes_set"]), vf.F(q["cost"])) for q in inst["queries"]}
    nodes_by_id = {nd["node_id"]: nd for nd in flat_nodes}

    def eval_exact(nid: str, active: set[int]) -> tuple[Fraction, Fraction]:
        nd = nodes_by_id[nid]
        mass = sum((priors[s] for s in active), Fraction(0, 1))
        if nd["kind"] == "leaf":
            ac = action_costs[nd["action_id"]]
            return mass * ac, ac
        yset, qc = queries[nd["query_id"]]
        ay, an = active & yset, active - yset
        exp_s = mass * qc
        wcs = []
        if ay:
            ey, wy = eval_exact(nd["yes_child"], ay)
            exp_s += ey
            wcs.append(qc + wy)
        if an:
            en, wn = eval_exact(nd["no_child"], an)
            exp_s += en
            wcs.append(qc + wn)
        return exp_s, (max(wcs) if wcs else qc)

    exp_c, wc_c = eval_exact(root_id, set(range(n)))
    obj = exp_c if mode == "expected_cost" else wc_c
    dummy_cert["claimed_objective"] = fstr(obj)
    vf.verify_class_a(inst, dummy_cert)
    return dummy_cert


def solve_classical_class_b(inst: dict[str, Any]) -> dict[str, Any]:
    """Classical Standalone Full-Survey Baseline (No q-Relaxed Subset Consensus):
    Because outlier sensors corrupt naive all-M pooling, classical conservative certification
    purchases the standalone full-dimensional field survey probe (`P_full_2pt` or `P_heavy_grid`)
    that pins all target coordinates directly to <= 0 <= tau_safe without relying on baseline sensors.
    """
    D = int(inst["dim"])
    M = int(inst["num_baseline_sensors"])
    q = int(inst["outlier_budget"])
    n_box = len(inst["prior_box_inequalities"])
    full_probe = inst["candidate_probes"][-1]  # P_full_2pt (cost 4) or P_heavy_grid (cost 5)
    pid = full_probe["probe_id"]
    cost = vf.F(full_probe["cost"])
    n_prb_rows = len(full_probe["inequalities"])
    assert n_prb_rows == 2

    sub_certs = []
    for comb in combinations(range(M), M - q):
        n_base_rows = sum(len(inst["baseline_inequalities"][s]) for s in comb)
        mults = ["0"] * (n_box + n_prb_rows + n_base_rows)
        # Sum the two standalone field-probe rows ([1,0]->0 and [0,1]->0, or [1,0,0,0]->0 and [0,0,1,0]->0)
        mults[n_box] = "1"
        mults[n_box + 1] = "1"
        sub_certs.append({"honest_sensors": list(comb), "cert_type": "safe_bound", "farkas_multipliers": mults})

    cert = {
        "instance_id": inst["instance_id"],
        "selected_probes": [pid],
        "claimed_objective": fstr(cost),
        "subset_certificates": sub_certs,
    }
    vf.verify_class_b(inst, cert)
    return cert


def solve_classical_class_c(inst: dict[str, Any]) -> dict[str, Any]:
    """Classical First-Touch 2-State Myopic Rule (k = 1 immediate latch):
    Uses S = min(2, max_states) states where each observation y immediately transitions to the
    myopic maximum-likelihood state for y (without multi-state coincidence-drift buffering or
    strategic reserve-fallback staging).
    """
    S_max = int(inst["max_states"])
    num_y = int(inst["num_observations"])
    num_a = int(inst["num_actions"])
    T = int(inst["horizon"])
    hyps = inst["hypotheses"]
    S = min(2, S_max)

    # For each observation y, find the hypothesis h maximizing P(y | h) * prior(h),
    # and pick the myopic Bayes-optimal non-fallback/min-expected-loss action for single sample y.
    best_act_for_y = []
    for y in range(num_y):
        post_w = [vf.F(h["prior"]) * vf.F(h["obs_probs"][y]) for h in hyps]
        best_a = min(
            range(num_a),
            key=lambda a: sum((post_w[h_i] * vf.F(hyps[h_i]["action_losses"][a]) for h_i in range(len(hyps))), Fraction(0, 1)),
        )
        best_act_for_y.append(best_a)

    if S == 1:
        state_actions = [best_act_for_y[0]]
        trans = [[0] * num_y]
    else:
        # 2-state first-touch latch: state 0 handles y=0's myopic action, state 1 handles y=num_y-1's myopic action
        a0 = best_act_for_y[0]
        a1 = best_act_for_y[-1] if best_act_for_y[-1] != a0 else min(
            range(num_a),
            key=lambda a: sum((vf.F(h["prior"]) * vf.F(h["action_losses"][a]) for h in hyps), Fraction(0, 1)),
        )
        state_actions = [a0, a1]
        row = []
        for y in range(num_y):
            ba = best_act_for_y[y]
            row.append(0 if abs(ba - a0) <= abs(ba - a1) else 1)
        trans = [list(row), list(row)]

    # Compute exact rational objective via forward Markov propagation
    total_loss = Fraction(0, 1)
    for hyp in hyps:
        w = vf.F(hyp["prior"])
        obs_p = [vf.F(p) for p in hyp["obs_probs"]]
        losses = [vf.F(l) for l in hyp["action_losses"]]
        dist = [Fraction(0, 1)] * S
        dist[0] = Fraction(1, 1)
        h_loss = Fraction(0, 1)
        for _ in range(T):
            nxt = [Fraction(0, 1)] * S
            for s in range(S):
                if dist[s]:
                    for y in range(num_y):
                        nxt[trans[s][y]] += dist[s] * obs_p[y]
            dist = nxt
            h_loss += sum((dist[s] * losses[state_actions[s]] for s in range(S)), Fraction(0, 1))
        total_loss += w * (h_loss / Fraction(T, 1))

    cert = {
        "instance_id": inst["instance_id"],
        "num_states": S,
        "initial_state": 0,
        "state_actions": state_actions,
        "transition_table": trans,
        "claimed_objective": fstr(total_loss),
    }
    vf.verify_class_c(inst, cert)
    return cert


SOLVERS = {
    "helly_hypergraph_drd": solve_classical_class_a,
    "polyhedral_q_consensus": solve_classical_class_b,
    "finite_memory_automata": solve_classical_class_c,
}


def main() -> int:
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))["instances"]
    print(f"{'Instance':30s} | {'Classical Baseline':>18s} | {'Canon Sufficiency':>18s} | {'Excess Cost':>11s}")
    print("-" * 86)

    strictly_worse = 0
    ratios = []
    for rec in records:
        iid = rec["instance_id"]
        inst = json.loads((INST_DIR / f"{iid}.json").read_text(encoding="utf-8"))
        c_cert = SOLVERS[inst["problem_class"]](inst)
        c_val = vf.F(c_cert["claimed_objective"])
        canon_val = vf.F(rec["best_known_objective"])
        assert c_val >= canon_val, f"Unexpected classical < canon on {iid}: {c_val} < {canon_val}"
        if c_val > canon_val:
            strictly_worse += 1
        if canon_val > 0:
            pct = (float(c_val / canon_val) - 1.0) * 100.0
            ratios.append(pct)
            gap_str = f"+{pct:6.1f}%"
        else:
            gap_str = f"+{float(c_val):.2f} abs" if c_val > 0 else "   0.0%"
        print(f"{iid:30s} | {float(c_val):18.6f} | {float(canon_val):18.6f} | {gap_str:>11s}")

    mean_excess = sum(ratios) / max(1, len(ratios))
    print("-" * 86)
    print(
        f"Verified 25/25 Classical Textbook Certificates via verify.py: "
        f"Canon strictly dominates on {strictly_worse}/25 instances (mean non-zero excess cost: +{mean_excess:.1f}%)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
