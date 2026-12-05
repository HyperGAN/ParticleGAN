# Reusable candidates, task gates and research studies

A candidate declares one global recipe and its execution prerequisites. A task owns the data, architecture, initialization, initial prior distribution and capacity, sampling, update budget and numerical gates. The recipe owns how the prior learns or freezes and how it is regularized. A study chooses the candidate, control, testable hypothesis, predictions, falsifier and stopping rule.

| Declaration | What the author supplies | What Forge binds |
| --- | --- | --- |
| Candidate (schema 3) | Reusable recipe, mechanisms, execution prerequisites and compatibility claims | Resolved public recipe and source-bound candidate revision |
| Task | Host, data, initial conditions, resources, sampling, evaluator and sustained thresholds | Execution and evaluation fingerprints and ownership receipt |
| Study (schema 1) | Candidate and control, view and tier, evidence selectors, competing explanation, prediction, falsifier and finite campaign | Task membership, exercised delta, evidence hashes, source, protocol, runtime and job bindings |

For example, `requires_capabilities: ["named_rng"]` says a host must support named RNG streams to execute the candidate or task. A *problem-side capability* describes an observable behavior a learner needs, such as recovering a target from incomplete observations. A task sidecar marks which behaviors the task isolates or exercises. Schema-1/2 idea cards may contain their original study intent. In schema 3 the study owns the hypothesis. [Capability guide](forge-capabilities.md) · [Field ownership](forge-field-boundaries.md)

View policy selects the required denominator. The study freezes the campaign and candidate caps. A task’s `resources.timeout_seconds` gives its per-job reservation and `execution.steps` its training limit. The study prediction and the task gate each get their own outcome.

## Complete small example

Trace an existing study through the declarations and receipt. The agent can read each one without running the experiment.

| Object | What to check in this example |
| --- | --- |
| [Candidate](../configs/forge/ideas/unified-v17.json) | `unified-v17` declares the global trainer delta against `unified-v16`. |
| [Task](../configs/forge/tasks/fl_law5_energy_action_frontier.json) | On the 25-mode grid, the declared gate includes coverage of all modes, high-quality fraction ≥ 0.90, mode-mass TV ≤ 0.12 and first pass by 60% of the budget. The task specifies five stable checks and hardware-specific energy bounds. |
| [Study](../configs/forge/studies/unified-v17-aligned-laws-v5-rtx-final-study.json) | In the existing `aligned-laws-v5` view, the study selects v17 against v16 on an RTX A6000, with a cap of 86,400 seconds. Its narrower prediction is final `modes >= 25` on this task. Its falsifier is final `modes < 25`. The earlier v16 record is cited as motivation. |
| [Frozen readout](../reports/forge/records/readout-4073c1be2458b0743355360e.json) | The task reports 25 modes and passes five terminal checks. The prediction was observed. The readout records `research_diagnostic` scope. Keep that scope when citing it. |

An earlier worked example used the retired `gaussian1d_acquisition` task and a draft pure-BCAP study. Its full candidate, task, budget and sample declarations remain available at their original revision. [Historical worked example](https://github.com/HyperGAN/ParticleGAN/blob/87d72c39b9f79c2d9702897c2d7d693afb2a236d/docs/forge-studies.md#complete-small-example)

## Prepare, plan and enqueue

Read the [experiment guide](../EXPERIMENTATION.md) and use `forge recall` to find relevant prior evidence. For a new question, scaffold a candidate and its companion draft study. The uppercase names below stand for your own declared IDs.

```sh
python -m experiments.forge new --id YOUR_CANDIDATE --parent EXISTING_CANDIDATE \
  --goal discriminator_stability --study-id YOUR_STUDY \
  --hypothesis "State the bounded research question"
```

Edit training mechanisms and `changed_factors` in the candidate. Edit selection,
hypothesis, original evidence path/selector/identity, numerical signatures,
competing explanation, scope and finite campaign in the study. Empty `task_map`
means the same declared tasks for the control; an explicit mapping must cover
every authorized task. Neither controls nor prior evidence silently launch runs.

```sh
python -m experiments.forge plan YOUR_CANDIDATE --study YOUR_STUDY \
  --show-boundaries
```

Planning writes nothing and trains nothing. Inspect `study_binding.actual_bindings`
and `expected.substantive_delta`. They use the same public task resolver as
execution. Review the generated cohort/task/job bindings and full reservation
ceiling. Finish the draft and set its study `status` to `ready`. Seed-only,
prose-only, inactive or descriptor-only changes, unsafe/mismatched evidence,
unsupported scope and insufficient caps cannot obtain admission by setting ready.

```sh
# Explicit submission freezes source and study bindings; starts no workers.
python -m experiments.forge enqueue YOUR_CANDIDATE --study YOUR_STUDY
python -m experiments.forge logs --follow --candidate YOUR_CANDIDATE
```

The study owns its campaign; omit `--campaign`. Optional view/tier/device/model
flags must agree with its declared scope. `run ... --study ... --gpus ...` remains
an explicit training action and must match the study's compute cohort.
Enqueue independently re-resolves trusted declarations and checks source bytes,
runtime, recipe, task gates, grouped jobs and the generated receipt before queue
mutation. The queue freezes the study ID and binding. Changing an admitted study
or its source/task/runtime requires another study ID; the same scientific round
cannot reset its cap through a new ID, narrative or campaign. Full reservations,
paid retries and shared jobs count under the existing queue-wide round accounting.

The compiled internal decision projection is generated compatibility data. It is
never stored in the candidate or edited as a second authoritative declaration.
Drafts and missing study bindings block new recipe admission. Bare configuration
IDs, schema downgrades and removal of a legacy embedded contract grant no bypass.

## Use the same candidate in another study

```sh
python -m experiments.forge study new --id SECOND_STUDY \
  --candidate YOUR_CANDIDATE --control YOUR_CONTROL \
  --view discriminator_stability --device cpu \
  --hypothesis "State another bounded question for the same recipe"
python -m experiments.forge plan YOUR_CANDIDATE --study SECOND_STUDY
```

Only the new study file is created. It can select another allowed view/tier,
control or prediction while using the byte-identical candidate. It starts draft
and needs the same evidence, finite scope and review. Study IDs change request
identity, not scientific job compatibility: exact recipe/task/source/runtime
jobs can share work and receipts. Different priors, sampling laws or sources
remain separate scientific cohorts. No unchanged experiment is automatically
rerun and no new study constitutes independent replication.

`tests/test_forge_studies.py` demonstrates this end to end with two studies,
different scopes, budgets and predictions, one unchanged candidate, shared queue
jobs and separate frozen readouts. It uses synthetic software receipts and runs
no training. Ordinary qualification still uses the full view and sustained gates.

## Read out the frozen study

```sh
python -m experiments.forge readout YOUR_CANDIDATE --study YOUR_STUDY \
  --conclusion "Name the prediction, measured outcome, margin and limits" \
  --comparison "Give the control result and which explanations still fit" \
  --next-action "State what observation would change the decision, or why this study stops"
```

Readout uses the saved queue request and compatible original receipts, not the
current candidate/study JSON. Each study gets a separate record identity and
prediction outcome. A prediction can be observed while scientific gates FAIL.
Missing, nonfinite, invalid or conflicting evidence remains incomplete. A
falsifier takes precedence; outcomes permit only stop/readout/review actions,
never automatic continuation or qualification. Shared receipts retain producer
request/study IDs and original hashes/costs; overlapping readouts are not summed
as additional training or independent experiments. Concluding one study does
not close another use of the recipe. Study readout refreshes compact memory
without regrading historical qualification snapshots or creating another goal
leaderboard.

## Compatibility and searches

Original v1 cards use the pinned legacy admission manifest. Original v2 cards
retain their embedded contract reader and frozen hashes. Do not delete a contract
or replace it with a new study on the old candidate: declare an explicit v3
successor. Saved requests, receipts and historical readouts require no migration
or current source reconstruction. No historical card/result is rewritten by this
refactor. The [historical decision guide](forge-decision-contract.md) documents
that format.

New [configuration-search specs](forge-configuration-search.md) use schema 2.
Their finite grid, hypothesis, tuning scope, deterministic selection and campaign
remain study responsibilities; protocol hashes and request bindings are generated.
Trials are reusable v3 configurations and do not inherit an embedded decision
contract or first-study hypothesis/report binding. Admission still verifies the
exact finite registered grid, mechanism signature, active axes, complete budgets,
source/runtime and candidate/task/job identities. Existing schema-1 studies and
configuration hashes retain their original semantics. A new search request also
freezes its study declaration; `readout CONFIGURATION --study SEARCH_ID` uses
that saved hypothesis and scope, including compatible reused receipts. Search selection and
prediction readouts cannot adopt defaults or bypass calibration.
