#!/usr/bin/env python3
"""SufficiencyBench v1.0 — Standalone Zero-Dependency Exact Rational Certificate Verifier.

Verifies solutions across all 3 canonical problem classes of Action Sufficiency Theory
(Voskresenskii, 2026, doi:10.5281/zenodo.25601138):
  - Class A (`helly_hypergraph_drd`): Sufficiency hypergraph decision-tree & fractional LP shut-off
    on instances with empty or sparse pairwise conflict graphs (Kneser K_suff, PG(2, q), triangles).
  - Class B (`polyhedral_q_consensus`): Multi-sensor q-relaxed rational polyhedral threshold
    certification & minimal anchor probe selection under adversarial sensor outliers.
  - Class C (`finite_memory_automata`): Finite-state clockless self-calibration & DMC channel
    decoding automata under strict state-count caps S.

Usage:
    python3 verify.py                      # Verify all 25 baseline certificates & SHA-256 seals
    python3 verify.py path/to/cert.json    # Verify a single candidate certificate against its instance
"""
from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INST_DIR = ROOT / "instances"
SOL_DIR = ROOT / "solutions"
RECORDS_PATH = ROOT / "baseline_records.json"
MANIFEST_PATH = ROOT / "MANIFEST_SHA256.txt"


def F(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val)
    if isinstance(val, list) and len(val) == 2:
        return Fraction(int(val[0]), int(val[1]))
    raise ValueError(f"Non-exact rational value rejected (floats forbidden): {val!r}")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_class_a(inst: dict[str, Any], cert: dict[str, Any]) -> tuple[Fraction, str]:
    """Class A: Sufficiency Hypergraph Decision Tree / Zero-Error Action Covering.
    Given world states Theta = {0..n-1} with rational prior weights p[theta], safe-action hyperedges
    U_a subset Theta, and binary queries Q_j subset Theta of rational cost c_j > 0:
    Verify a deterministic decision tree where every reachable leaf L has some safe action a_L
    covering all states in L (L subseteq U_{a_L}), and compute exact expected query+action cost
    (or worst-case depth, per `objective_mode`).
    """
    n = int(inst["num_states"])
    priors = [F(x) for x in inst["priors"]]
    if len(priors) != n or sum(priors) != Fraction(1, 1) or any(p <= 0 for p in priors):
        raise ValueError("Invalid instance priors")
    safe_edges = {a["id"]: set(a["covers"]) for a in inst["safe_actions"]}
    action_costs = {a["id"]: F(a["cost"]) for a in inst["safe_actions"]}
    queries = {q["id"]: (set(q["yes_set"]), F(q["cost"])) for q in inst["queries"]}
    mode = inst["objective_mode"]  # "expected_cost" or "worst_case_cost"

    nodes = {nd["node_id"]: nd for nd in cert["tree_nodes"]}
    root_id = cert["root_id"]

    def eval_subtree(nid: str, active: set[int], visited: set[str]) -> tuple[Fraction, Fraction]:
        """Returns (weighted_expected_cost_over_active, max_path_cost_over_active)."""
        if nid in visited:
            raise ValueError(f"Cycle detected in decision tree at node {nid}")
        if nid not in nodes:
            raise ValueError(f"Missing tree node {nid}")
        nd = nodes[nid]
        visited2 = visited | {nid}
        if nd["kind"] == "leaf":
            act_id = nd["action_id"]
            if act_id not in safe_edges:
                raise ValueError(f"Unknown action {act_id} at leaf {nid}")
            if not active.issubset(safe_edges[act_id]):
                uncovered = sorted(active - safe_edges[act_id])
                raise ValueError(f"Unsafe action {act_id} at leaf {nid}: uncovered states {uncovered}")
            ac = action_costs[act_id]
            mass = sum((priors[s] for s in active), Fraction(0, 1))
            return mass * ac, ac
        elif nd["kind"] == "query":
            qid = nd["query_id"]
            if qid not in queries:
                raise ValueError(f"Unknown query {qid} at node {nid}")
            yes_set, qcost = queries[qid]
            act_yes = active & yes_set
            act_no = active - yes_set
            mass = sum((priors[s] for s in active), Fraction(0, 1))
            exp_sum = mass * qcost
            wc_list: list[Fraction] = []
            if act_yes:
                ey, wy = eval_subtree(nd["yes_child"], act_yes, visited2)
                exp_sum += ey
                wc_list.append(qcost + wy)
            if act_no:
                en, wn = eval_subtree(nd["no_child"], act_no, visited2)
                exp_sum += en
                wc_list.append(qcost + wn)
            wc = max(wc_list) if wc_list else qcost
            return exp_sum, wc
        else:
            raise ValueError(f"Invalid node kind {nd['kind']}")

    exp_cost, wc_cost = eval_subtree(root_id, set(range(n)), set())
    val = exp_cost if mode == "expected_cost" else wc_cost
    claimed = F(cert["claimed_objective"])
    if val != claimed:
        raise ValueError(f"Objective mismatch: computed {val} != claimed {claimed}")
    return val, f"{mode}={val}"


def verify_class_b(inst: dict[str, Any], cert: dict[str, Any]) -> tuple[Fraction, str]:
    """Class B: Polyhedral q-Relaxed Multi-Sensor Threshold Certification & Anchor Probe Selection.
    Given M baseline sensors + K candidate field probes of cost c_k over D-dimensional rational state x,
    outlier budget q among baseline sensors, and safety threshold H(x) <= tau_safe:
    Verify:
      1) Selected field probe subset P subset {0..K-1} (measured without outlier at given anchor reading y_P);
      2) For EVERY subset J of M - q baseline sensors (all C(M, M-q) honest combinations), either:
         - Dual Farkas/Motzkin non-negative multipliers lambda >= 0 certify H(x) <= ub_J <= tau_safe
           directly from the active inequalities A_J x <= b_J, OR
         - Infeasibility multipliers lambda >= 0 certify 0 <= -1 (that subset J is mutually inconsistent).
    Objective: total rational field-probe cost sum_{k in P} c_k (minimized).
    """
    D = int(inst["dim"])
    M = int(inst["num_baseline_sensors"])
    q = int(inst["outlier_budget"])
    tau_safe = F(inst["tau_safe"])
    h_vec = [F(v) for v in inst["target_gradient"]]
    h_off = F(inst["target_offset"])  # H(x) = h_vec . x + h_off

    base_rows = inst["baseline_inequalities"]  # each sensor i gives list of [a_vec, rhs]
    if len(base_rows) != M:
        raise ValueError("baseline_inequalities length != M")
    box_rows = inst["prior_box_inequalities"]  # always valid [a_vec, rhs]
    probes = {p["probe_id"]: p for p in inst["candidate_probes"]}

    chosen_probes: list[str] = cert["selected_probes"]
    if len(set(chosen_probes)) != len(chosen_probes):
        raise ValueError("Duplicate probes in selected_probes")
    total_cost = Fraction(0, 1)
    probe_ineqs: list[tuple[list[Fraction], Fraction]] = []
    for pid in chosen_probes:
        if pid not in probes:
            raise ValueError(f"Unknown probe_id {pid}")
        total_cost += F(probes[pid]["cost"])
        for row in probes[pid]["inequalities"]:
            probe_ineqs.append(([F(z) for z in row[0]], F(row[1])))

    box_ineqs = [([F(z) for z in row[0]], F(row[1])) for row in box_rows]

    # Enumerate all C(M, M-q) subsets of size M - q
    from itertools import combinations

    req_subsets = list(combinations(range(M), M - q))
    cert_map = {tuple(entry["honest_sensors"]): entry for entry in cert["subset_certificates"]}
    if set(req_subsets) != set(cert_map.keys()):
        raise ValueError(f"Expected {len(req_subsets)} honest-subset dual certificates, got {len(cert_map)}")

    for comb in req_subsets:
        entry = cert_map[comb]
        # Assemble active system A x <= b in deterministic order: box + chosen_probes + sensors in comb
        sys_rows: list[tuple[list[Fraction], Fraction]] = list(box_ineqs) + list(probe_ineqs)
        for s_idx in comb:
            for row in base_rows[s_idx]:
                sys_rows.append(([F(z) for z in row[0]], F(row[1])))
        mults = [F(m) for m in entry["farkas_multipliers"]]
        if len(mults) != len(sys_rows) or any(m < 0 for m in mults):
            raise ValueError(f"Invalid Farkas multipliers on subset {comb}")
        lhs = [Fraction(0, 1)] * D
        rhs = Fraction(0, 1)
        for m_val, (avec, bval) in zip(mults, sys_rows):
            if m_val:
                for d in range(D):
                    lhs[d] += m_val * avec[d]
                rhs += m_val * bval
        ctype = entry["cert_type"]
        if ctype == "infeasible":
            if any(lhs[d] != 0 for d in range(D)) or rhs >= 0:
                raise ValueError(f"Farkas infeasibility check failed on subset {comb}: lhs={lhs}, rhs={rhs}")
        elif ctype == "safe_bound":
            if lhs != h_vec:
                raise ValueError(f"Farkas gradient mismatch on subset {comb}: {lhs} != {h_vec}")
            ub = rhs + h_off
            if ub > tau_safe:
                raise ValueError(f"Bound {ub} exceeds tau_safe={tau_safe} on subset {comb}")
        else:
            raise ValueError(f"Unknown cert_type {ctype}")

    claimed = F(cert["claimed_objective"])
    if total_cost != claimed:
        raise ValueError(f"Probe cost mismatch: {total_cost} != {claimed}")
    return total_cost, f"probe_cost={total_cost} ({len(req_subsets)} subsets certified)"


def verify_class_c(inst: dict[str, Any], cert: dict[str, Any]) -> tuple[Fraction, str]:
    """Class C: Finite-Memory Automaton Synthesis under Strict State Cap S.
    Given a finite horizon H (or exact stationary Markov transition over S states), observation alphabet Y,
    action alphabet A, state cap S_max, and rational loss matrix L(theta, a) under world hypotheses Theta:
    Verify a deterministic S-state automaton (S <= S_max):
      - transition delta: [0..S-1] x [0..|Y|-1] -> [0..S-1]
      - output action act: [0..S-1] -> [0..|A|-1]
      - initial state s0 in [0..S-1]
    by exact rational forward probability propagation (zero Monte Carlo!) over horizon T.
    """
    S_max = int(inst["max_states"])
    num_y = int(inst["num_observations"])
    num_a = int(inst["num_actions"])
    T = int(inst["horizon"])
    hypotheses = inst["hypotheses"]  # list of {prior, obs_dist: [P(y=0),...], action_loss: [L(a=0),...]}

    S = int(cert["num_states"])
    if not (1 <= S <= S_max):
        raise ValueError(f"State count S={S} violates 1 <= S <= {S_max}")
    s0 = int(cert["initial_state"])
    if not (0 <= s0 < S):
        raise ValueError("Invalid initial_state")
    delta = cert["transition_table"]  # S x num_y
    act = cert["state_actions"]       # length S
    if len(delta) != S or any(len(row) != num_y for row in delta):
        raise ValueError("Invalid transition_table dimensions")
    if any(not (0 <= nxt < S) for row in delta for nxt in row):
        raise ValueError("Transition target out of range")
    if len(act) != S or any(not (0 <= a < num_a) for a in act):
        raise ValueError("Invalid state_actions")

    total_expected_loss = Fraction(0, 1)
    prior_sum = Fraction(0, 1)
    for hyp in hypotheses:
        w = F(hyp["prior"])
        prior_sum += w
        obs_p = [F(p) for p in hyp["obs_probs"]]
        losses = [F(l) for l in hyp["action_losses"]]
        if len(obs_p) != num_y or sum(obs_p) != Fraction(1, 1):
            raise ValueError("Invalid hypothesis obs_probs")
        if len(losses) != num_a:
            raise ValueError("Invalid hypothesis action_losses")

        dist = [Fraction(0, 1)] * S
        dist[s0] = Fraction(1, 1)
        hyp_loss = Fraction(0, 1)
        for _t in range(T):
            # Step 1: Receive observation y and transition; then execute action of new state (or pre-obs state per convention)
            nxt_dist = [Fraction(0, 1)] * S
            for s in range(S):
                ps = dist[s]
                if ps:
                    for y in range(num_y):
                        nxt_dist[delta[s][y]] += ps * obs_p[y]
            dist = nxt_dist
            step_loss = sum((dist[s] * losses[act[s]] for s in range(S)), Fraction(0, 1))
            hyp_loss += step_loss
        total_expected_loss += w * (hyp_loss / Fraction(T, 1))

    if prior_sum != Fraction(1, 1):
        raise ValueError("Hypothesis priors do not sum to 1")
    claimed = F(cert["claimed_objective"])
    if total_expected_loss != claimed:
        raise ValueError(f"Automaton expected loss {total_expected_loss} != claimed {claimed}")
    return total_expected_loss, f"avg_loss={total_expected_loss} (S={S}/{S_max}, T={T})"


VERIFIERS = {
    "helly_hypergraph_drd": verify_class_a,
    "polyhedral_q_consensus": verify_class_b,
    "finite_memory_automata": verify_class_c,
}


def verify_single(cert_path: Path) -> tuple[str, Fraction, str]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    inst_id = cert["instance_id"]
    inst_path = INST_DIR / f"{inst_id}.json"
    if not inst_path.exists():
        raise FileNotFoundError(f"Instance {inst_path} not found")
    inst = json.loads(inst_path.read_text(encoding="utf-8"))
    if inst["instance_id"] != inst_id:
        raise ValueError("instance_id header mismatch")
    pclass = inst["problem_class"]
    val, detail = VERIFIERS[pclass](inst, cert)
    return inst_id, val, detail


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        cp = Path(argv[1])
        inst_id, val, detail = verify_single(cp)
        print(f"[PASS] {inst_id}: exact objective = {val} ({float(val):.6f}) | {detail}")
        return 0

    # Full benchmark audit: SHA-256 seals + all baseline certificates against baseline_records.json
    if not MANIFEST_PATH.exists() or not RECORDS_PATH.exists():
        print("Missing MANIFEST_SHA256.txt or baseline_records.json", file=sys.stderr)
        return 1

    expected_hashes: dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            h, rel = s.split(None, 1)
            expected_hashes[rel.strip()] = h.strip()

    for rel, exp_h in expected_hashes.items():
        actual_h = sha256_file(ROOT / rel)
        if actual_h != exp_h:
            print(f"[FAIL] SHA-256 seal broken on {rel}: {actual_h} != {exp_h}", file=sys.stderr)
            return 1

    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))["instances"]
    discrepancies = 0
    for rec in records:
        iid = rec["instance_id"]
        sol_path = SOL_DIR / f"{iid}.cert.json"
        _, val, detail = verify_single(sol_path)
        rec_best = F(rec["best_known_objective"])
        lb = F(rec["proven_lower_bound"])
        if val != rec_best or val < lb:
            print(f"[DISCREPANCY] {iid}: val={val}, record={rec_best}, lb={lb}", file=sys.stderr)
            discrepancies += 1
        else:
            gap_tag = "OPTIMAL" if val == lb else f"OPEN_GAP (LB={lb})"
            print(f"[PASS] {iid:28s} | obj={str(val):12s} | {gap_tag:18s} | {detail}")

    print(
        f"\nSufficiencyBench v1.0 Audit Complete: {len(records)}/{len(records)} instances verified, "
        f"{len(expected_hashes)} SHA-256 seals intact, DISCREPANCIES = {discrepancies}."
    )
    return 0 if discrepancies == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
