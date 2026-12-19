# The agent research loop for GAN stabilization

<a id="repeatable-theory-to-experiment-hill-climb-playbook"></a>

**Theory ↔ capability ↔ experiment.** Start at either end.

- **From theory to experiment**, predict when training will break down. Name the ability a learner would need to avoid that failure. Find a test whose controls can distinguish that ability from a shortcut.
- **From experiment to theory**, find the measurement that surprised you. Check what the test really measured and which explanations still fit. A result can change the recipe, the test, the capability definition or the theory.

The capability connects the two directions. Different recipes can try to meet
the same demand. Different theories can explain the same observation. Revising
the explanation leaves the original measurement intact.

## Why a passing control changed the question

**Observation.** A GAN critic scores real and generated samples. If it learns
to recognize the training set, its feedback can steer the generator toward
copying those examples. In the [original RTX A6000 study](theory-learnings.md#finite-data-critic-observations),
Unified-v17 showed this problem in just one of three conditions. Compare
the overfitting ratios at update 1,600.

- **A · Large critic, fresh data throughout (−0.13).** The large critic
  learned when new examples kept arriving.
- **B · Small critic, 256 fixed examples (0.31).** Even that small dataset
  could support learning with a smaller critic.
- **C · Large critic, the same 256 examples (2.03).** Here the critic scored
  training examples far above held-out ones.

The overfitting ratio (`r_v`) is a signed score gap divided by a positive scale.
A negative value means held-out examples scored higher on average. Above one,
they scored below generated samples. The [probe](../benchmarks/toy_audit/api_finite_sample_memorization.py#L322-L345)
stabilizes the denominator of the [theoretical ratio](theory-laws.md#theorem-c1-empiricalpopulation-support-singularity--full-batch-persistence)
when the training and generated scores are close.

**Theory.** Why would seeing more examples per update help? It reduces noise
from sampling a minibatch. Even using all 256 at once would still leave only
256 distinct examples to learn from. The working theory separates
[minibatch estimation error](theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)
from [finite-dataset memorization](theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization).
The full-batch case is a prediction here. The study used batches of 64.

**Capability.** Can the critic [generalize beyond the training set](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md)
while continuing to teach the generator? A critic that gives every example the same
score could hide a gap. The [three-arm experiment](../reports/forge/experiments/cap_finite_sample_critic_memorization.md#numerical-passfail-thresholds)
checks `r_v`, critic slope, sample novelty and quality together.

**Intervention.** The [initial Unified-v18 recipe](theory-learnings.md#critic-memorization-interventions)
combined smoothing of the critic's training inputs with control of its
convolutional weight updates. Arm C's `r_v` fell from **2.03 to 0.226**.
The experiment passed. Yet arm A's feature FID, a sample quality measure where
lower is better, worsened from **18.2 to 41.13** against a ceiling of **45**.

**Next prediction.** Could slower learning explain the smaller gap? On a
larger task, genuine recovery should preserve early held-out quality as well
as prevent late memorization. That became an explicit check. The same
[empirical record](theory-learnings.md#critic-memorization-interventions)
documents a later v18 revision that reached **13.83** on arm A of this small
probe. Transfer to a larger task requires separate evidence.

## How to read a capability matrix cell

1. **Find the tests.** In the [capability matrix](../reports/forge/technique-inventory.md#capability-matrix),
   Unified-v21 recorded **1/3** for finite-sample critic generalization on
   NVIDIA L4, revision 27. [Compare the three results](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md#family-unified).
   The original test passed. The conditional and small-batch tests failed.
   The cell counts whole-task passes on active
   isolating probes. A probe **isolates** a capability when its gates and
   controls distinguish it from shortcuts. A task that only **exercises** it
   can pass another way. The [Law 2.4 entry](../reports/forge/LAWS_HUB.md#law2_gen)
   includes a fourth, contextual test. A recipe can describe a mechanism for
   this law while still missing a measured target.
2. **Find the failed condition.** In the [conditional experiment](../reports/forge/experiments/cap_cond_finite_sample_memorization.md),
   the large critic passed its checks. The [recorded failure](../reports/forge/families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization)
   came from the **small critic** on the fixed dataset. Its final feature FID
   was **57.76** (limit 55) and its `r_v` was **0.610** (limit 0.55).
   The gate required three consecutive passing checks at the end.
3. **Revisit the explanation.** The original large-critic diagnosis cannot
   explain this failure by itself. What changes for a small critic when it
   receives a condition along with the sample? The [follow-up analysis](../reports/unified-v22-direction-2026-12-18.md#22-cap_cond_finite_sample_memorization-tier-2-stretch--narrow-critic-cliff)
   calls its proposed mechanism a “root cause.” Treat that as a hypothesis.
   The task result alone leaves the cause open.

To trace the same links locally without launching training, run this from
the repository root with `jq` installed. It shows the declared theory, tasks
and gates. The [compact receipt](../reports/forge/technique-receipts/714c06be0ae94f68a24fa9e4ebf3e928.json)
records the run identity, the final measurements and the verdict. To recheck
all three observations independently, you need the [original archived files](forge-artifact-resolver.md)
for this attempt. Their hashes let you verify a restored copy.

```sh
python -m experiments.forge alignment --details | jq '
  "resist_finite_sample_critic_memorization" as $c |
  {theory: .theory_by_capability[$c],
   tasks: .coverage.by_capability[$c],
   gates: .by_task.cap_cond_finite_sample_memorization.isolation_metrics[$c]}'
```

### Which energy total applies to Unified-v21?

The [selection record](../configs/forge/selections/family-current-v1.json)
quotes 548.84 kJ for the revision 26 comparison. The
[frozen Unified-v21 snapshot](../reports/forge/technique-evidence/ced38a411fcb3e24f0fb0ff29bca83de0ab52cf00e253c86fdf24fe14d41ee84.json)
at source `28e07bfc8` identifies 78 runs on NVIDIA L4. Summing
`cost.energy.joules_total` in the [compact receipts](../reports/forge/technique-receipts/)
for the 71 [revision 26 tasks](../configs/forge/view-history/discriminator_stability-v26.json)
gives **547.01 kJ**. The full revision 27 run, including the seven added
tasks, used **686.11 kJ**. The [matched comparison](../reports/unified-v22-direction-2026-12-18.md#1-audited-unified_v21-baseline-and-scope)
uses the 71-task sum. The original selection record and grades remain unchanged.

## Overview: The 7-Step Closed Loop

```mermaid
flowchart TD
    O["Compare a predicted outcome with its receipt"] --> C["Identify what the learner needed to do"]
    C --> T["Ask which theory predicts the contrast"]
    T --> S["Choose competing explanations and a discriminating measurement"]
    S --> R["Declare a recipe change, protected capabilities and a bounded study"]
    R --> E["Run the frozen experiment and controls"]
    E --> O
    O -->|"An existing result is ambiguous"| P["Inspect saved diagnostics or improve the probe"]
    P --> C
    O -->|"Prediction survives the controls"| H["Freeze a prediction on an untouched task"]
    H --> O
    O -->|"No justified next measurement within budget"| X["Record the uncertainty and stop"]
```

The receipts describe what happened. The agent interprets discrepancies, proposes explanations and records what would change its mind. Forge resolves the declared recipe and protocol, applies task gates, and retains each outcome under its original scope. Follow the [experiment workflow](../EXPERIMENTATION.md) and [repository contracts](../AGENTS.md).

## Step 1 — Define a Fast Isolating 3-Curve Experiment

Start with a recorded prediction and its observed metric. A surprise may be a numerical failure, a passing control with a much smaller margin, or success through an unanticipated path. Recall prior studies and inspect saved diagnostics before budgeting a run. A blocked host or missing measurement leaves the scientific question open.

### 1.1 The 3-Curve Causal Contrast Pattern

Choose a contrast for which plausible explanations predict different outcomes.
In the [critic example](#why-a-passing-control-changed-the-question), compare C
with A to hold critic size fixed, then C with B to hold the dataset fixed.
All three arms use the same recipe. Other tasks may need a different control,
such as damaging the learned imputer to detect an evaluator that bypasses it.
Use the least costly measurement within the declared budget whose possible
outcomes would change the next decision.

### 1.2 Mandatory Code-Path & Contract Verification

Check that the small test exercises the relevant public loss, penalty, optimizer and sampler. A change in input size can change which implementation runs. Declare the task’s architecture, target, initial prior, update budget, sampling law, observation cadence and sustained gates. Compare trainers on the same data sequence with protocol seed 0, the public deterministic initializer and checkpointed constructor, data, training-noise and evaluation streams. Test the scorer with oracle and destructive controls. Publish the numerical outcome and actual-training GIF for a toy. [Experiment creation guide](forge-new-experiment.md) · [Public-API toy contract](../reports/toy_audit/api_contract/README.md)

## Step 2 — Mechanistic Diagnosis & Problem-Side Capability Audit

### 2.1 Mechanistic Probes (Not Loss Curves or Visual Guessing)

Inspect the observables that distinguish the explanations. A memorizing critic can give good-looking feature distances while pulling samples toward training examples. Compare held-out and training scores, generated-sample novelty, critic slope and the quality trajectory. Preserve the evaluator’s actual definition of each statistic. [Finite-sample task contract](../configs/forge/tasks/cap_finite_sample_critic_memorization.json)

### 2.2 Capability Audit & Solution-Mechanism Bleed Guard

Look for the observable learning demand in the [capability catalog](../configs/forge/capabilities.json). If a known capability has only bypassable tests, improve its probe. If the observed difference cannot yet be attributed, describe it in the readout, including which rival explanations still fit. When a distinct demand becomes measurable, name what a learner must be able to do, its observables and its bypass risks. A task may `exercise` several capabilities and `isolate` none. A new capability can remain unisolated while a suitable control is being designed. [Problem-side capabilities](forge-capabilities.md)

## Step 3 — Theorem, Law & Principle Audit

### 3.1 Theoretical Independence Test

Ask what the existing account predicts when the suspected cause is removed. Finite-batch estimation error and finite-dataset memorization lead to different predictions. Using the entire fixed training set removes minibatch subsampling error on that set, while a sufficiently flexible critic can still memorize the examples. This is a reason to distinguish the two obstructions. A numerical failure of one recipe, on its own, leaves several explanations viable.

### 3.2 Pure-Theory vs. Empirical Decoupling & Schema Stability

If an existing account predicts the contrast, reuse it. If it needs revision, give the conditions, competing explanation, distinguishing observable, and a prospective falsifier. State conjectures as conjectures and supply a derivation for mathematical identities. A later experiment can narrow, split, merge or retire the explanation. Keep the mathematical claim in the [working theory](theory-laws.md) and its measured support or counterexample in the [empirical record](theory-learnings.md). Preserve the identities and section anchors used by earlier studies.

## Step 4 — Update the `Theory -> Capability -> Experiment` Dependency Graph

Record the result in the study readout even if it has no catalog entry yet. For a measured new demand, register the capability, its observables and known bypasses. Add supported theory bindings in [the laws registry](../configs/forge/laws.json). The task documentation declares `isolates` and `exercises`. Forge derives the mapping from tasks to laws through those capabilities. The [catalog guide](forge-capabilities.md) describes how to represent gaps.

Check that IDs, links and anchors resolve and that the publication agrees with the declarations. Read `unisolated_capabilities` and `unexercised_capabilities` as research findings. For each relevant gap, record which control or observation could close it. Historical views retain their assignments, gates and receipts when the current taxonomy changes.

```sh
python -m experiments.forge validate
pytest -q tests/test_forge_capabilities.py tests/test_aligned_laws_v2_registry.py tests/test_laws_registry_law5.py
```

## Step 5 — Document Empirical Findings & Refine the Process

Use the existing `conclusion`, `comparison` and `next_action` fields of the readout. In `conclusion`, identify the prediction and report its observed metric and margin. In `comparison`, name the compatible controls and what their results still permit. In `next_action`, identify the cheapest admissible measurement that would change the choice of recipe, experiment or explanation, or state why the study stops. Keep stdout, per-update traces and checkpoints in the artifact archive. Link the compact receipt under its original source and hardware cohort. [Study and readout guide](forge-studies.md) · [Artifact resolver](forge-artifact-resolver.md)

Keep the task verdict and the prediction separate. In the [critic example](#why-a-passing-control-changed-the-question),
the streaming arm passed, yet the loss of quality changed the next prediction.

## Step 6 — Multi-Hypothesis Hill-Climb with Strict Negative & Regression Gates

### 6.1 Hypothesis & Recipe Discipline

Choose the capability a candidate should gain and the capabilities it should preserve. Make the trainer delta explicit, including any prior update or regularizer. Each candidate uses one global recipe across the selected tasks. Freeze its control, prediction, falsifier, competing explanation, compatible source/runtime, finite budget and stopping rules in the study. The task host executes the resolved recipe, and fresh-process continuation must reproduce all behavior-changing state and consumed streams. [Field ownership](forge-field-boundaries.md) · [Study contracts](forge-studies.md)

### 6.2 Mandatory Multi-Gate Verification Ladder

Use the gates and budgets declared by the task, study and view. For the finite-sample case the small test measures recovery on arm C while arms A and B check healthy learning. Additional controls check risks such as blurring genuine discrete targets, slowing the critic, or breaking checkpoint continuation. Record actual margins and failures across these regimes. Preserve numerical FAIL, BLOCKED, ERROR, INVALID, INCOMPLETE, TIMEOUT and unmeasured results separately. [Problem list](../reports/forge/problems.md) · [Capability matrix](../reports/forge/technique-inventory.md#capability-matrix)

Energy informs two decisions. Compare recipes by measured **joules to sustained quality** at matched quality target, reliability requirement and hardware cohort. Include the energy spent on failures, recovery and retuning when estimating total cost. A per-step measurement explains part of that cost. To choose the next experiment, compare the cost of resolving the remaining uncertainty. Reusing a compatible trajectory can answer a question at lower cost than a new job. A transfer claim may need an untouched task. [Energy objective](theory-laws.md#41-formal-variational-objective-energy-action)

## Step 7 — Hand-Off with Explicit Falsifiable Large-Scale Predictions

Before examining an untouched task’s results, freeze the recipe and control identities, data and architecture, initial prior, update and evaluation protocol, hardware cohort, budget and competing predictions. Specify a quantitative failure mode, the observation that would distinguish explanations and how it would change the next action. For the finite-data critic this means checking both early held-out quality and late divergence under the same recipe. An adverse result returns to diagnosis with the original gate and receipt intact. Calibration and independent confirmation remain requirements for scientific default adoption. [Experimental scope](theory-learnings.md#1-epistemic-governance-and-experimental-scope)

## Quick-Reference Summary

| Evidence in hand | Next decision |
| --- | --- |
| Execution blocked or evidence missing | Resolve the named prerequisite, recover the original artifact or record the gap. |
| Several capabilities could explain the measured discrepancy | Inspect saved observables or design a discriminating control. Keep attribution open. |
| Compatible isolating probe misses its declared threshold | Reconsider the recipe mechanism and its prediction. |
| An unexpected pass is possible through a shortcut | Close the bypass and validate the scorer before attributing a capability. |
| A measurable demand survives the controls and the working theory misses the contrast | Propose an explanation and freeze a prediction that distinguishes it on a fresh task. |
| Required gates hold but a passing control loses margin | Carry the regression and its rival explanation into the next bounded decision. |

## Related References

[Forge workflow](../EXPERIMENTATION.md) · [Research glossary](../RESEARCH_GLOSSARY.md) · [Experiments, capabilities and working theory](../reports/forge/LAWS_HUB.md)
