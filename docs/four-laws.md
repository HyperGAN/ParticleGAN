# Redirect: The Four Laws Document Has Been Split

> [!NOTE]
> `docs/four-laws.md` has been refactored into two cleanly decoupled canonical documents:
> - **[`docs/theory-laws.md`](theory-laws.md)** — **Pure, implementation-independent mathematical theory** (cross-cutting gauge, plug-in-bias & empirical-generalization principles, six modular learning laws with semantic IDs, and the overarching variational `J-to-Q` action functional).
> - **[`docs/theory-learnings.md`](theory-learnings.md)** — **Empirical record, epistemic governance, falsified-claims ledger, recipe/implementation postmortems, hardware-cohort energy decompositions, and audit provenance** (`P0`–`P10` and `readout-*.json`).
>
> This stub preserves all historical section anchors referenced by [`configs/forge/laws.json`](../configs/forge/laws.json), [`reports/forge/LAWS_HUB.md`](../reports/forge/LAWS_HUB.md), generated experiment/family reports, and archived audit tracks so legacy links never break.

---

## Quick Section Redirect Map

| Legacy `docs/four-laws.md` Section | New Canonical Location(s) |
| :--- | :--- |
| §1 Preamble, Epistemic Governance & Crosswalk | [`theory-laws.md` §1](theory-laws.md#1-preamble-scope-and-open-ended-taxonomy) · [`theory-learnings.md` §1](theory-learnings.md#1-epistemic-governance-and-experimental-scope) |
| Cross-Cutting Symmetries, Plug-in Bias & Empirical Generalization | [`theory-laws.md` §2](theory-laws.md#2-cross-cutting-mathematical-principles) |
| Law 1 (`law1_aniso`, `law1_highd_rank`, `law1_chart`) | [`theory-laws.md` §3.1](theory-laws.md#31-representational-chart-representational-and-chart-economy) · [`theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy) |
| Law 2 (`law2_slope`, `law2_dissip`, `law2_deriv`, `law2_gen`) | [`theory-laws.md` §3.2](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [`theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry) |
| Law 3 (`law3_obs`, `law3_metric`, `law3_cond_fiber`, `law3_bigan_inv`) | [`theory-laws.md` §3.3](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [`theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability) |
| Law 4 (`law4_narrow_trust`, `law4_bn_conv`, `law4_cond`, `law4_game`) | [`theory-laws.md` §3.4](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [§3.5](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [§3.6](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) · [`theory-learnings.md` §3.4–3.6](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) |
| Law 5 (`law5_step`, `law5_action`) & Overarching Energy Objective | [`theory-laws.md` §4](theory-laws.md#4-overarching-variational-action-functional-energy-optimal-learning) · [`theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings) |
| §3 Cross-Law Couplings & Sufficiency Limits | [`theory-laws.md` §5](theory-laws.md#5-cross-law-couplings-scope-boundaries-and-limits-of-sufficiency) · [`theory-learnings.md` §3.7](theory-learnings.md#37-cross-law-compensation-and-experimental-confounders) |
| §5–§6 Concrete Families, Companion Audits & Provenance | [`theory-learnings.md` §5](theory-learnings.md#5-companion-index-concrete-families-and-provenance) |

---

## 1. Preamble, Scope, and Epistemic Governance

- **Theory framing, open-ended taxonomy & `laws.json` crosswalk:** [`docs/theory-laws.md` §1](theory-laws.md#1-preamble-scope-and-open-ended-taxonomy)
- **Epistemic governance, single-seed caveats, `BLOCKED` calibration & prospective-prediction bar:** [`docs/theory-learnings.md` §1](theory-learnings.md#1-epistemic-governance-and-experimental-scope)
- **Falsified, narrowed & revised claims ledger:** [`docs/theory-learnings.md` §2](theory-learnings.md#2-falsified-narrowed-and-revised-claims-ledger)

---

## 2. Preserved Legacy Law Anchors (`configs/forge/laws.json` Schema v2)

### Law 1 — Representational & Chart Economy

- **Pure theory (`representational-chart`):** [`docs/theory-laws.md` §3.1](theory-laws.md#31-representational-chart-representational-and-chart-economy) (with cross-cutting [Principle A](theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) & [Principle B](theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Empirical verification & failure postmortems (`P7`, `law1_aniso`, `law1_highd_rank`, `law1_chart`):** [`docs/theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy)

### Law 2 — Potential Force & Dissipation Geometry

- **Pure theory (`potential-force`):** [`docs/theory-laws.md` §3.2](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) (whitened slope & logit gauge, pointwise normal bundle $`N_x\mathcal{M}`$, unbiased mixed-AD faithfulness, finite-sample potential generalization & empirical-peak smoothness)
- **Empirical verification & failure postmortems (`P6`, `P2`, `P3`, `law2_slope`, `law2_dissip`, `law2_deriv`, `law2_gen`):** [`docs/theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry)

### Law 3 — Observation, Metric & Fiber Identifiability

- **Pure theory (`identifiability`):** [`docs/theory-laws.md` §3.3](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) (observation injectivity, intrinsic/feature-space transport, conditional fiber & bidirectional inversion)
- **Empirical verification & failure postmortems (`P2`, `law3_obs`, `law3_metric`, `law3_cond_fiber`, `law3_bigan_inv`):** [`docs/theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability)

### Law 4 — Realizable, Conditioned, Contractive Dynamics

Former Law 4 has been decomposed into **three clean mathematical peers** in [`docs/theory-laws.md`](theory-laws.md):
- **Pullback Geometry & Operator Conditioning (`pullback-geometry`, `law4_narrow_trust`, `law4_bn_conv`, spectral `law4_cond`):** [`docs/theory-laws.md` §3.4](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [`docs/theory-learnings.md` §3.4](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)
- **Online Temporal Filtering & Scale Memory (`temporal-filtering`, scale/quantization `law4_cond`):** [`docs/theory-laws.md` §3.5](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [`docs/theory-learnings.md` §3.5](theory-learnings.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)
- **Symplectic Multi-Player & Multi-Objective Game Dynamics (`symplectic-game`, `law4_game`):** [`docs/theory-laws.md` §3.6](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) · [`docs/theory-learnings.md` §3.6](theory-learnings.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)

### Law 5 — Finite-Action Physical Work Efficiency

Former Law 5 and former §4 have been unified into the **overarching variational action functional (`energy-action`)** minimized subject to the six mathematical laws (while mapping directly to Forge's graded operational gates `law5_step` and `law5_action`):
- **Pure variational formulation (`energy-action`):** [`docs/theory-laws.md` §4](theory-laws.md#4-overarching-variational-action-functional-energy-optimal-learning)
- **Nine-category hardware energy decomposition, RTX A6000 `RoF`/`RoR` crossover & cohort measurements (`P6`, `P8`, `P9`):** [`docs/theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings)

---

## 3. Relationships Between the Laws

- **Architecture scope, cross-law couplings & limits of sufficiency:** [`docs/theory-laws.md` §5](theory-laws.md#5-cross-law-couplings-scope-boundaries-and-limits-of-sufficiency)
- **Empirical cross-law compensation & experimental confounders:** [`docs/theory-learnings.md` §3.7](theory-learnings.md#37-cross-law-compensation-and-experimental-confounders)

## 4. Overarching Objective: Energy-Optimal Learning

- **Formal variational objective, WFR organizing factorization & minimum-energy mechanism principle:** [`docs/theory-laws.md` §4](theory-laws.md#4-overarching-variational-action-functional-energy-optimal-learning)
- **Nine-category energy decomposition & hardware-cohort evidence:** [`docs/theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings)

## 5. Concrete Family Implementations & Evidence

- **Leaderboards, `LAWS_HUB.md` & individual family reports:** [`docs/theory-learnings.md` §5.1](theory-learnings.md#51-current-leaderboards-and-concrete-family-formulations)

## 6. Evidence Ledger, Research Backlog, and Open Forge Environment

- **Companion audit reports (`P0`–`P10`), failure analyses & core references:** [`docs/theory-learnings.md` §5.2–5.3](theory-learnings.md#52-companion-audit-postmortem-and-governance-reports)
