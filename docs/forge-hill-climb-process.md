# Repeatable Theory-to-Experiment Hill-Climb Playbook

> [!NOTE]
> **Epistemic boundary:** This playbook standardizes how ParticleGAN turns an observed large-scale training failure into a fast (<2 min/run) isolating Forge experiment, updates the [`Theory <-> Capability <-> Experiment`](forge-capabilities.md) dependency graph, and hill-climbs candidate formulations under strict negative and regression gates. Passing a fast isolating experiment and screening sentinel suite earns a **preregistered large-scale validation hypothesis** — never automatic scientific qualification or public-default adoption (see [`AGENTS.md`](../AGENTS.md) and [`docs/theory-learnings.md` §1](theory-learnings.md#1-epistemic-governance-and-experimental-scope)).

---

## Overview: The 7-Step Closed Loop

```mermaid
flowchart TD
    LS["Observed Large-Scale Failure"] --> S1["1. Fast Isolating 3-Curve Experiment (<2 min/run)"]
    S1 --> S2["2. Mechanistic Diagnosis & Capability Audit"]
    S2 --> S3["3. Theorem, Law & Principle Audit"]
    S3 --> S4["4. Theory -> Capability -> Experiment Graph Update & Validate"]
    S4 --> S5["5. Empirical Record & Process Refinement"]
    S5 --> S6["6. Multi-Hypothesis Hill-Climb + Strict Negative/Regression Gates"]
    S6 -->|"Regresses sentinel or fails 3-curve contrast"| S2
    S6 -->|"All gates green"| S7["7. Large-Scale Validation Hand-Off (Preregistered Falsifiable Predictions)"]
    S7 -->|"Large-scale falsifies hypothesis"| S1
```

Every iteration enforces [`AGENTS.md`](../AGENTS.md) non-negotiables: **protocol seed `0`**, **zero seed-sweeping**, **public-API execution**, **one global recipe across all tasks**, **zero task-host repairs or silent fallbacks**, **faithful numerical `FAIL` over formula-changing `PASS`**, and **bulk raw logs kept out of Git**.

---

## Step 1 — Define a Fast Isolating 3-Curve Experiment

**Objective:** Reproduce the causal failure mechanism in `<2 minutes/run` on a single GPU without running the expensive large-scale job, while proving the failure is *specific to the hypothesized interaction* rather than a generic optimization or sample-count artifact.

### 1.1 The 3-Curve Causal Contrast Pattern

Construct a deterministic public-API benchmark with known continuous ground truth $`P_Y`$, held-out test draws $`\mathcal{D}_{\text{test}} \sim P_Y`$, and three matched arms executed under the identical incumbent recipe:

| Arm | Experimental Condition | Expected Incumbent Outcome | What Passing/Failing Rules Out |
| :--- | :--- | :---: | :--- |
| **Arm A** | **Large Capacity / Infinite Stream** (e.g., Large $`D`$, $`N = \infty`$) | **PASS** | Rules out pure architecture, optimizer, or high-capacity instability independent of finite $`N`$ |
| **Arm B** | **Small Capacity / Finite Dataset** (e.g., Small $`D`$, fixed $`\mathcal{D}_{\text{train}}`$ of size $`N`$) | **PASS** | Rules out insufficient sample count $`N`$ alone or an unsolvable target distribution |
| **Arm C** | **Large Capacity / Finite Dataset** (e.g., Large $`D`$, same fixed $`\mathcal{D}_{\text{train}}`$ of size $`N`$) | **FAIL** | Isolates the exact capacity-vs-sample failure mode (e.g., critic memorization / late breakout) |

*(Analogous 3-curve contrasts apply to any interaction failure: e.g., depth × skip connections, scale × precision, or conditioning × stratum sparsity — always pairing two passing single-factor controls against one failing interaction arm.)*

### 1.2 Mandatory Code-Path & Contract Verification

1. **Verify identical recipe code path:** Confirm the fast benchmark enters the **exact** loss, penalty, and optimizer branch that fails at large scale (e.g., matching tensor rank, spatial resolution/dimension threshold, and dispatch flags rather than falling back to a low-D flat-vector transport branch that bypasses the adversarial critic).
2. **Enforce the [public-API toy contract](../reports/toy_audit/api_contract/README.md) & [new-experiment guide](forge-new-experiment.md):**
   - Execute through public `GANTrainer`, `get_recipe`, and `particlegan.init`.
   - Use protocol seed `0`, isolated checkpointed RNG streams (constructor, data, training-noise, evaluation), and explicit `execution.prior_contract: "recipe_owned_v1"`.
   - Freeze numerical pass/fail bounds, observation cadence, and held-out evaluation protocol *before* hill-climbing; verify the scorer with oracle + destructive controls and render an actual-training GIF.
   - Keep raw stdout, per-step JSONL traces, and checkpoints out of Git.

---

## Step 2 — Mechanistic Diagnosis & Problem-Side Capability Audit

**Objective:** Measure *why* Arm C fails relative to Arms A and B using quantitative geometric, spectral, gradient, and dynamical probes — then determine whether [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) is missing a problem-side **Capability**.

### 2.1 Mechanistic Probes (Not Loss Curves or Visual Guessing)

Compare Arm C against Arms A and B across the trajectory, recording concrete mechanism-discriminating observables such as:
- Distribution-level vs. held-out generalization gaps (e.g., $`D(\text{train})`$, $`D(\text{test})`$, $`D(\text{fake})`$, affine-invariant overfitting ratio $`r_v = (\mathbb{E}[D_{\text{train}}] - \mathbb{E}[D_{\text{test}}]) / (\mathbb{E}[D_{\text{train}}] - \mathbb{E}[D_{\text{fake}}])`$, held-out $`\mathcal{D}_{\text{test}}`$ generation quality, and **nearest-neighbor train-vs-held-out novelty ratio** `nn_gen_ratio` — critical because coarse low-dimensional Feature-FID can stay deceptively low while a memorizing critic pulls $`G`$ to copy $`\mathcal{D}_{\text{train}}`$ atoms and drives $`r_v > 1`$).
- Spatial force geometry across endpoints, chords, and local perturbations (raw vs. whitened $`\lVert \nabla_x D \rVert_2`$, local peak concavity / symmetric perturbation drop $`D(x_r) - \frac{1}{2}[D(x_r + \sigma u) + D(x_r - \sigma u)]`$, off-atom flank slopes).
- Operator norms, weight trajectories, effective functional step size $`\lVert \Delta D(x) \rVert`$, cross-batch gradient coherence, and prior interaction (e.g., fixed Gaussian vs. adaptive particle prior).

### 2.2 Capability Audit & Solution-Mechanism Bleed Guard

Inspect [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) and [`docs/forge-capabilities.md`](forge-capabilities.md):
- If an existing capability already isolates the exact failure mode without bypass shortcuts, reuse it.
- If no existing capability discriminates the failure (e.g., every existing capability passes on $`N = \infty`$ or small capacity while Arm C fails), define a new problem-side capability entry with:
  1. **Strict problem-side ID & title:** Must name **what the learner must do**, never **how** a concrete recipe does it. Verify programmatically against `check_solution_mechanism_bleed` in [`experiments/forge/capabilities.py`](../experiments/forge/capabilities.py) (zero recipe, family, optimizer, or solver names).
  2. **Exact schema fields:** `id`, `title`, `description`, `domain_scope` (`general_dl` | `generative` | `adversarial` | `variational_work`), `primary_observables`, `bypass_risks`, and `theory_anchors`.
  3. **Honest `bypass_risks`:** Explicitly record every shortcut that could mask absence of the capability (such as $`N = \infty`$ streams, low-capacity critics, training-set-only evaluation, endpoint-only gradient diagnostics, parallel direct-OT channels, or indiscriminate blurring that breaks discrete atomic supports).
  4. **Disjoint `isolates` vs. `exercises`:** In the task sidecar, place the capability in `isolates` *only* if the 3-curve / control structure closes all known bypasses; list contextual capabilities in `exercises`.

---

## Step 3 — Theorem, Law & Principle Audit

**Objective:** Determine whether the newly surfaced capability is already explained by an existing Law/Sub-Law/Principle in [`docs/theory-laws.md`](theory-laws.md), or whether it exposes a genuinely missing **Cross-Cutting Principle**, **Modular Law**, **Sub-Law**, or **Formal Theorem/Obstruction**.

### 3.1 Theoretical Independence Test

Before adding a new Principle, Law, or Sub-Law, prove **sharp mathematical separation** from existing ones — for example:
- Does the obstruction persist when all existing laws/principles are satisfied? (E.g., finite-dataset empirical-support memorization persists even at full-batch $`B = N`$ and exact deterministic derivatives $`K = d`$, strictly separating it from Principle B's finite-batch/low-rank plug-in bias which vanishes as $`B \to \infty, K \to d`$.)
- State formal, falsifiable theorems with exact conditions, prior literature, operational criteria, falsification criteria, and explicit cross-law couplings (e.g., non-blurring duality against genuinely discrete atomic targets).

### 3.2 Pure-Theory vs. Empirical Decoupling & Schema Stability

- **Pure math only in [`docs/theory-laws.md`](theory-laws.md):** Zero recipe/preset names, class names, `file:line` references, or `readout-*` hashes. Verify against the automated full-file implementation-independence guard in [`tests/test_aligned_laws_v2_registry.py`](../tests/test_aligned_laws_v2_registry.py) and [`tests/test_laws_registry_law5.py`](../tests/test_laws_registry_law5.py).
- **Standalone pure-math controls:** Add deterministic numerical tests verifying every newly stated mathematical identity/obstruction theorem (modeled on [`tests/test_laws_registry_law5.py`](../tests/test_laws_registry_law5.py)).
- **Zero historical disruption:** Preserve `configs/forge/laws.json` `schema_version: 2`, existing `variational_principle` factors, existing `legacy_aliases`, all 44 `configs/forge/family-documentation/*.json` entries, pinned historical views (`aligned-laws-v3`/`v4`/`v5`, archived `view-history/*.json`), and all historical receipts byte-for-byte.

---

## Step 4 — Update the `Theory -> Capability -> Experiment` Dependency Graph

**Objective:** Wire the full RBAC-disintermediated dependency graph so `deduce_task_laws()` and `deduce_law_experiments()` automatically connect the theory, capability, and new Forge experiment with **zero blind spots (`unisolated_capabilities == []`)**.

Update all graph surfaces in lockstep:
1. **[`docs/theory-laws.md`](theory-laws.md)** (and legacy anchor stub **[`docs/four-laws.md`](four-laws.md)**): Add/update the Principle, Law/Sub-Law, formal theorems, crosswalk table, and cross-law coupling diagram.
2. **[`configs/forge/capabilities.json`](../configs/forge/capabilities.json)**: Register the new problem-side capability with verified `theory_anchors` matching exact GitHub heading slugs in `docs/theory-laws.md`.
3. **[`configs/forge/laws.json`](../configs/forge/laws.json)**: Bind the capability into:
   - the active `principles` entry (if cross-cutting),
   - **exactly one** `theory_domains` entry (preserving the strict disjoint partition of all capabilities), and
   - its operational `laws` -> `sub_laws` entry.
4. **Task & Sidecar declarations:** Register `configs/forge/tasks/<task_id>.json`, its view assignment, and `configs/forge/task-documentation/<task_id>.json` with canonical `laws` and disjoint `capabilities: {"isolates": [...], "exercises": [...]}`.
5. **Human-readable documentation:** Update **[`docs/forge-capabilities.md`](forge-capabilities.md)** (catalog table & count) and **[`RESEARCH_GLOSSARY.md`](../RESEARCH_GLOSSARY.md)** (if new canonical terms or sub-laws were added).
6. **Verify graph integrity (read-only, zero training):**

```sh
python -m experiments.forge validate
pytest -q tests/test_forge_capabilities.py tests/test_aligned_laws_v2_registry.py \
  tests/test_laws_registry_law5.py tests/test_docs_links.py
python -m experiments.forge compile --summaries-only
python -m experiments.forge compile --check
```

Confirm zero broken links/anchors, zero solution-mechanism bleed, zero divergent task sidecars, and `unisolated_capabilities == []`.

---

## Step 5 — Document Empirical Findings & Refine the Process

**Objective:** Preserve durable scientific evidence while keeping Git lean and preventing tribal knowledge from going stale.

1. Record the 3-curve baseline numbers, exact active code path, mechanistic probe measurements, negative-control outcomes, and failure postmortem in **[`docs/theory-learnings.md`](theory-learnings.md)** and a compact study readout under `reports/forge/`.
2. Store bulk stdout, JSONL traces, checkpoints, and raw dumps locally/untracked; commit compact final metrics, provenance receipts, reproduction commands, and actual-training GIFs.
3. Update **this playbook** (`docs/forge-hill-climb-process.md`) whenever a hill-climb exposes a new confounder, sentinel blind spot, or validation pitfall.

---

## Step 6 — Multi-Hypothesis Hill-Climb with Strict Negative & Regression Gates

**Objective:** Design, implement, and test **multiple distinct mechanistic hypotheses** grounded in Step 3's theorems on the fast 3-curve experiment, advancing only candidates that pass every negative control, invariant, and Forge regression gate.

### 6.1 Hypothesis & Recipe Discipline

- **Parallel mechanistic hypotheses:** Formulate at least 2–3 distinct candidate mechanisms motivated directly by Step 2–3 diagnostics (not blind hyperparameter grid searches or seed sweeps).
- **Clean recipe versioning:** Implement new candidates as a distinct versioned preset (leaving the incumbent preset, `DEFAULT_RECIPE`, and historical cohort identities untouched). Never add task-host repairs, post-optimizer patches, or silent fallbacks.
- **Core structural constraints (unless explicitly studying a separate declared family):**
  - Strictly **clock-free** (zero step counters, epoch schedules, or hidden warmup/decay clocks; verified by `clockfree_audit_measurement_v1` and source audit).
  - **Constant learning rate** and **zero spectral normalization (SN)** unless explicitly declared as a separate formulation cohort.
  - **One unchanged global recipe** across all tasks; zero per-task branching or target-size cheating.
  - **Complete checkpointing:** Checkpoint every behavior-changing state and consumed RNG stream, verified by fresh-process subprocess save/reload continuation across mechanism activation boundaries.

### 6.2 Mandatory Multi-Gate Verification Ladder

A candidate advances only after clearing **all five gates** on protocol seed `0`:

| Gate | What Is Verified | Concrete Checks / Representative Sentinels |
| :--- | :--- | :--- |
| **Gate 1: 3-Curve Isolator** | Fixes Arm C without hurting Arms A or B | `Large D / finite N` flips `FAIL -> PASS` (low $`r_v`$, improved held-out $`\mathcal{D}_{\text{test}}`$ quality); `Large D / N = ∞` and `Small D / finite N` remain `PASS` |
| **Gate 2: Targeted Negative Controls** | Zero side-effect regressions on opposing regimes | Discrete atomic (`bytegan_hypercube8`, `fl_law1_noisy_atomic_codebook_v2` — **zero atomic blurring**); Overpowered $`D`$ on $`N = \infty`$ (`nash_overpowered_critic_ring16` — **zero healthy-$`D`$ throttling**); High-D spatial/GN/ViT/codim-1 (`bn_dcgan_rgb32_b256_diagnostic`, `fl_law2_groupnorm_and_vit_sprites_v2`, `cap_curved_normal_dissipation`, `fl_law2_pure_adversarial_codim1`) |
| **Gate 3: Clock-Free, Scale & Continuation** | Preserves core invariance & determinism contracts | `clockfree_audit_measurement_v1`, `fl_law44_two_scale_stationary`, fresh-process checkpoint continuation across activation boundaries, AST primitive bans |
| **Gate 4: Throughput & Memory (`energy-action`)** | Accounts for compute, VRAM, syncs & optimizer state | `dcgan_performance_r256` (`experiments/law4_optimizer_profiler.py`): step `ms/step`, peak VRAM (`MiB`), optimizer state `B/param`, host–device syncs, and cohort-isolated NVML `J/step` / `J-to-Q` |
| **Gate 5: Forge Study & Suite Regression** | Zero regressions across existing Forge tiers | Run declared Forge study (`plan` -> `run` -> `board` -> `readout`), keeping failures visible and updating the single current leaderboard only from compatible evidence |

---

## Step 7 — Hand-Off with Explicit Falsifiable Large-Scale Predictions

**Objective:** Convert a winning fast-isolator candidate into a rigorous **preregistered prospective prediction** before spending large-scale GPU hours (see [`docs/theory-laws.md` §1.1](theory-laws.md#11-purpose-and-strict-decoupling) and [`docs/theory-learnings.md` §1](theory-learnings.md#1-epistemic-governance-and-experimental-scope)).

Every large-scale validation hand-off MUST record the following five items **before** launching the large-scale job:

1. **Frozen Candidate Identity:** Exact Git commit, preset/candidate ID, recipe diff against the incumbent control, and verification that the identical global recipe is used without per-task tuning.
2. **Large-Scale Target Contract:** Dataset size $`N`$, input dimension $`d`$, generator/critic parameter counts $`P_G, P_D`$, batch size, precision, constant LR, zero SN, and augmentation contract.
3. **Quantitative Predictions:** Explicit numerical bounds predicted at matched epoch/step checkpoints relative to the incumbent control (e.g., critic overfitting ratio $`r_v`$, train-vs-test logit gap $`\mathbb{E}[D_{\text{train}}] - \mathbb{E}[D_{\text{test}}]`$, held-out generation quality metric such as FID/Recall/manifold error, and throughput/VRAM overhead ceiling).
4. **Competing Hypotheses & Discriminating Measurements:** State what alternative explanation could mimic success (e.g., merely slowing critic learning rate, or blurring high-frequency detail) and name the diagnostic observable that distinguishes true generalization from that artifact (e.g., early-epoch convergence parity with the incumbent on held-out quality + high-frequency/discrete fidelity).
5. **Exact Falsification Criterion & Loop-Back Trigger:** State the exact numerical outcome that falsifies the candidate on the large-scale job — triggering an honest failure record in `docs/theory-learnings.md` and a return to **Step 1 / Step 2** to tighten the fast isolator's fidelity to the large-scale regime.

---

## Quick-Reference Summary

| Step | Primary Artifact(s) | Exit Gate |
| :-: | :--- | :--- |
| **1** | Fast 3-curve task JSON, host/adapter, scorer + GIF | `Arm A PASS`, `Arm B PASS`, `Arm C FAIL` in `<2 min/run`; exact failing code path confirmed |
| **2** | Mechanistic diagnostics + Capability entry in `configs/forge/capabilities.json` | Root mechanism measured; `check_solution_mechanism_bleed` passes; honest `bypass_risks` |
| **3** | Pure-math Principle/Law/Sub-Law & Theorems in `docs/theory-laws.md` + math controls | Sharp separation from existing laws; zero concrete recipe terms; math control tests pass |
| **4** | `configs/forge/laws.json`, task sidecar, `docs/forge-capabilities.md` | `forge validate` + capability/law/link tests PASS; `unisolated_capabilities == []` |
| **5** | `docs/theory-learnings.md`, compact readout, playbook refinement | Empirical measurements recorded; bulk raw logs excluded from Git |
| **6** | Versioned candidate preset + Forge study + sentinel & `r256` profiles | Arm C `PASS`, Arms A/B `PASS`, zero sentinel regressions, clock-free/VRAM/speed accounted |
| **7** | Preregistered large-scale hand-off record | Frozen identity, quantitative predictions, discriminating probes, and falsifier recorded pre-run |

---

## Related References

- **Repository rules & scientific boundaries:** [`AGENTS.md`](../AGENTS.md) · [`RESEARCH_GLOSSARY.md`](../RESEARCH_GLOSSARY.md)
- **Forge workflow & experiment creation:** [`EXPERIMENTATION.md`](../EXPERIMENTATION.md) · [`docs/forge-new-experiment.md`](forge-new-experiment.md) · [`reports/toy_audit/api_contract/README.md`](../reports/toy_audit/api_contract/README.md)
- **Problem-side capabilities & disintermediation:** [`docs/forge-capabilities.md`](forge-capabilities.md) · [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) · [`experiments/forge/capabilities.py`](../experiments/forge/capabilities.py)
- **Canonical mathematical theory & empirical learnings:** [`docs/theory-laws.md`](theory-laws.md) · [`docs/theory-learnings.md`](theory-learnings.md) · [`configs/forge/laws.json`](../configs/forge/laws.json)
