# The agent research loop for GAN stabilization

<a id="repeatable-theory-to-experiment-hill-climb-playbook"></a>

A large critic trained on 256 examples learned to separate training examples from held-out examples. With streaming data, the same large critic stayed healthy. A smaller critic also stayed healthy on the same 256 examples. Those results changed the question from “How do we stabilize a large critic?” to “Can a large critic learn from finite data while preserving its ability to learn from fresh examples?” That distinction gave the next recipe a capability to target and a control to protect. [Experiment and gates](../reports/forge/experiments/cap_finite_sample_critic_memorization.md) · [GAN stabilization findings and open questions](theory-learnings.md)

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

Choose a contrast for which plausible explanations predict different outcomes. In the critic example, three arms shared one incumbent recipe.

| Arm | Matched comparison | What it tests |
| --- | --- | --- |
| A | Large critic, streaming data | Can the large critic learn with a fresh supply of examples? |
| B | Small critic, finite dataset | Can a smaller critic learn from this fixed dataset? |
| C | Large critic, the same finite dataset | Does the combination of finite data and high capacity produce the observed breakout? |

The contrasts narrow the diagnosis. Other tasks may need a different control, such as damaging the learned imputer to detect an evaluator that bypasses it. Use the least costly measurement within the declared budget whose possible outcomes would change the next decision.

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

For example, the finite-data overfitting ratio reached **2.03 under v17 and 0.226 under v18** on the recorded probe. The streaming arm passed under both recipes, but its feature FID worsened from **18.2 to 41.13** against a ceiling of 45. A smaller generalization gap could reflect real recovery or a critic that learns more slowly. Those passing-control margins explain why the large-scale handoff asks for early held-out quality as well as suppression of the late breakout. [Measured results and prospective handoff](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry)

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
