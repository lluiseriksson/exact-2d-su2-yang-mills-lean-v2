# Exact Two-Dimensional SU(2) Yang--Mills Theory (v2)

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden — `editor@airr.science`)  
**AIRR Record:** `ARR-2026-1DNF7Z9F579X8SQA` (v2) — https://airr.science/papers/ARR-2026-1DNF7Z9F579X8SQA/  
**Release Tag:** `v1.0.1`  
**License:** MIT (code & Lean formalization), CC-BY-4.0 (manuscript), CC0-1.0 (metadata)

## Overview

This repository provides the reproducible three-tier verification artifact accompanying Version 2 of *Exact Two-Dimensional SU(2) Yang--Mills Theory: Weyl Integration, Heat-Kernel Positivity, Original-Edge Tree--Cotree Gauge Fixing, and the Exact Simple-Loop Area Law* (`ARR-2026-1DNF7Z9F579X8SQA`).

### Tier 1 — Standalone Zero-Mathlib Lean 4.36.0 (`lean/`)
- `lean/Exact2DSU2YangMills.lean` — zero-Mathlib (`Init` only) formalization covering:
  - Concrete non-abelian SU(2) subgroup $Q_8$ (`Q8.q8_nonabelian`, `Q8.q8_trace_isClassFn`)
  - Exact 3-spoke $K_3$ and arbitrary finite-valence star gauge equivalences (`threeSpokeGaugeEquiv`, `threeSpoke_class_density_factorizes`, `finiteStarGaugeEquiv`, `finiteStar_diag_invariant_slice`)
  - Global rooted spanning-tree vertex map (`vertexTreeGaugeEquiv`), global edge-space tree--cotree bijection (`edgeTreeCotreeEquiv`), simultaneous walk-holonomy transport (`walkHolonomy_gaugeTransform`, `closedWalk_classFn_gauge_invariant`), and tree-edge trivialization (`treeEdge_gauged_to_one`)
  - Certified simple-boundary disk Euler and Regime A / Regime B tree--cotree counts plus concrete disk instances ($K_3$, $W_4$, $2\times 2$ grid)
  - All-order Chebyshev $U_n(\pm 1)$, Clebsch--Gordan product rule (`chebU_clebsch_gordan`), first-rail and Weyl Catalan-moment recurrences, Casimir spectrum, modewise heat-kernel semigroup, and permutation-invariant binary elimination schedules
- `lean/AuditAxioms.lean` — audits all 29 principal declarations (`propext`, `Classical.choice`, `Quot.sound` only; 0 `sorry`, 0 warnings, 0 `native_decide`, 0 custom axioms).

### Tier 2 — AST-Audited Zero-Float Exact Symbolic Verifier (`verification/` & `tests/`)
- `verification/verify_zero_float.py` — self-auditing zero-float SymPy verifier (rejects all `float` literals, `float()`, `evalf`/`N`, and numerical libraries via AST check) verifying:
  - $S^3$ hyperspherical first-rail moments ($0 \le k \le 12$)
  - Exact Weyl moments $\mu_{2k} = C_k/4^k$ and Chebyshev $U_n$ orthogonality ($0 \le n,m \le 8$)
  - Singularity-free orbital Chebyshev integral ($0 \le m \le 8$, including $\pm 1$ endpoints)
  - Exact Jacobi triple product heat-kernel identity in $\mathbb{Q}[x][[q]]$ through $q^{28}$
  - Noncommutative symbolic tree--cotree transport on $K_3$ and $2\times 2$ disks
  - Exact $S^2$ Clebsch--Gordan fusion coefficients $N_{n,p}^q$ ($0 \le n,p,q \le 4$)
- `tests/test_verification.py` — `pytest -W error` suite (7/7 tests).

### Tier 3 — Numerical Diagnostics & Vector Figures (`experiments/` & `figures/`)
- `experiments/generate_figures.py` — numerical cross-check of character series vs. Jacobi triple product (discrepancy $< 10^{-12}$), Weyl unit mass, $S^2 \to \mathbb{R}^2$ convergence, and vector PDF figure generation (`figures/fig1_heat_kernel_and_area_law.pdf`, `figures/fig2_tree_cotree_gauge_fixing.pdf`).

## Quick Reproduction

```bash
# Tier 1: Lean 4.36.0 strict compilation & axiom audit
cd lean
lean -DwarningAsError=true -o Exact2DSU2YangMills.olean Exact2DSU2YangMills.lean
LEAN_PATH=. lean -DwarningAsError=true AuditAxioms.lean

# Tier 2: Zero-float exact symbolic verification
cd ..
pytest -W error -v tests/test_verification.py

# Tier 3: Numerical diagnostics & vector PDF figures
python experiments/generate_figures.py
```
