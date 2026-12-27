# SufficiencyBench v1.0 — Certified Exact-Rational Benchmark for Action Sufficiency, Polyhedral `q`-Relaxed Consensus, and Finite-Memory Automata

[![Benchmark DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25693560.svg)](https://doi.org/10.5281/zenodo.25693560)
[![Monograph DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25601138.svg)](https://doi.org/10.5281/zenodo.25601138)
[![ORCID 0009-0001-8385-9704](https://img.shields.io/badge/ORCID-0009--0001--8385--9704-a6ce39)](https://orcid.org/0009-0001-8385-9704)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**SufficiencyBench** is a compact, cryptographically sealed (`SHA-256`), zero-dependency benchmark suite of **25 exact-rational discrete and polyhedral optimization instances** accompanying the monograph *Action Sufficiency, Resource Economy, and Distributed Intelligence* (Aleksei Voskresenskii, December 2026, [`doi:10.5281/zenodo.25601138`](https://doi.org/10.5281/zenodo.25601138)).

Following the spirit of `TSPLIB`, `CSPLib`, and `Palomar`, **floating-point tolerances are strictly prohibited**: every candidate solution is an explicit witness certificate (`decision tree`, `Farkas/Motzkin dual multiplier table`, or `S-state deterministic transition table`) audited in exact arbitrary-precision rational arithmetic (`fractions.Fraction`) by a single zero-dependency Python 3 file (`verify.py`).

---

## Problem Classes (`25` Sealed Instances)

1. **Class A — Helly-Gap Sufficiency Hypergraph Decision Trees (`A01`–`A09`, `helly_hypergraph_drd`):**
   Min-expected-cost and min-depth covering of safe-action hypergraphs $\mathcal{H} = \{U_a\}$ whose pairwise conflict graph $G_{\mathrm{pair}}$ is **completely empty** ($E_{\mathrm{pair}} = \varnothing$, so pairwise graph measures predict $0$ bits), including Kneser sufficiency hypergraphs $K_{\mathrm{suff}}(2k+1, k)$, finite projective planes $PG(2, q)$ ($q = 2, 3, 4$), Shannon-entropy action-run inversions, and Berger fallback shut-off thresholds (*Theorems 25 & 26*).
2. **Class B — Polyhedral `q`-Relaxed Multi-Sensor Consensus & Minimal Anchor Selection (`B01`–`B08`, `polyhedral_q_consensus`):**
   Minimum-cost field probe selection under up to $q$ adversarial baseline sensor outliers over $2\text{D}/4\text{D}$ systematic/layer shift spaces $(S, B)$. A valid certificate must supply explicit non-negative rational Farkas/Motzkin multipliers proving $H(x) \le \tau_{\mathrm{safe}}$ (or mutual infeasibility) across **all** $\binom{M}{M-q}$ honest sensor subsets (*Chapter 5 & Lean 4 package `polyhedral-q-relaxed-threshold-certification`*).
3. **Class C — Finite-Memory Clockless Self-Calibration & Decoding Automata (`C01`–`C08`, `finite_memory_automata`):**
   Synthesis of deterministic finite-state machines (`S ∈ {2, 3, 4, 5, 6, 8, 11}` states, zero external clock) minimizing exact rational finite-horizon Bayes risk across symmetric/asymmetric channels, ternary sensors, rare catastrophic drifts, and reserve safe-action fallbacks (*Theorems 20 & 25A(3)*). Several `OPEN_FINITE_MEMORY_OR_HELLY_GAP` instances (`A02, A03, A06, C03..C08`) retain non-zero gaps between the best known constructive witness and the unconstrained infinite-memory / LP lower bound—inviting exact `SAT / CP-SAT / MIP / VeriPB` improvements.

---

## One-Command Verification (`< 1s`, Zero External Packages)

Requires only Python 3.10+ standard library:

```bash
# Verify all 25 instance SHA-256 seals and all 25 baseline certificates
python3 verify.py

# Run classical textbook baselines (Hyafil-Rivest Shannon / Pairwise GBS, standalone survey, k=1 latch)
# and audit their exact rational gap against Action Sufficiency certificates (+216.9% mean excess cost across 23/25 instances)
python3 classical_baselines.py

# Verify a custom candidate certificate against a sealed instance
python3 verify.py solutions/C08_ht_s11_coincidence_counter.cert.json
```

---

## Submitting New Records

To claim an improved primal upper bound on any `OPEN` instance in `baseline_records.json`:
1. Do not modify `instances/*.json` (`verify.py` enforces `MANIFEST_SHA256.txt`).
2. Submit a PR replacing `solutions/<instance_id>.cert.json` such that `python3 verify.py` exits with `0` and reports a strictly smaller exact rational objective than `best_known_objective`.

## Citation

```bibtex
@software{voskresenskii2026sufficiencybench,
  author       = {Voskresenskii, Aleksei},
  title        = {{SufficiencyBench v1.0: Certified Exact-Rational Benchmark for Action Sufficiency, Polyhedral q-Relaxed Consensus, and Finite-Memory Automata}},
  year         = {2026},
  month        = dec,
  version      = {v1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25693560},
  url          = {https://doi.org/10.5281/zenodo.25693560}
}

@misc{voskresenskii2026sufficiency,
  author       = {Voskresenskii, Aleksei},
  title        = {Action Sufficiency, Resource Economy, and Distributed Intelligence},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25601138},
  url          = {https://doi.org/10.5281/zenodo.25601138}
}
```
