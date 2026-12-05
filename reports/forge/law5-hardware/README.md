# Which archived measurements can answer the Law 5 questions?

At `6434cf086`, the archives support five within-source comparisons of measured energy per 256×256 DCGAN update. They also contain eight direct whole-run GPU counter readings at confirmed quality checkpoints on the paired 25-mode grid and Conv64 task. **Neither Law 5 capability has a qualifying isolator.** The 256×256 workload has no quality gate, and every frontier row is missing its pre-run idle-power baseline. [Law 5 measurement definitions](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting) · [Frontier sidecar](../../../configs/forge/task-documentation/fl_law5_energy_action_frontier.json)

## What can be compared now?

The deterministic audit reads the eight archived `studies/*energy-benchmark.json` publications. Of 36 R256 rows, 24 identify the executed source and PyTorch version, match the workload, record an idle baseline and zero starting utilization with reported contention false, and reconcile total and idle-subtracted energy against the same measured window. Twenty rows have a comparator within the same publication, source, GPU model, and PyTorch version. Four are singletons. The other twelve have incomplete source/runtime identity or differing task, candidate, or window. The tool lists the reason for each row. These are the archive’s recorded hardware conditions. A pre-run utilization sample cannot prove exclusive occupancy throughout a run. [Profiler](../../../experiments/law4_optimizer_profiler.py) · [Audit](../../../experiments/forge/law5_hardware_audit.py)

Two examples illustrate what the meter establishes. All rows used 5 warm-up and 50 measured updates with a resident batch pair of 16 images. Peak memory is the PyTorch allocator peak during the measured window. Compare within each pair.

| GPU and source | Candidate | Median ms/update | Gross J/update | Idle-subtracted J/update | Peak allocated MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| L4, `5c522b84b` | Axiom v4 | 62.05 | 4.385 | 2.710 | 859.5 |
| L4, `5c522b84b` | Unified v14 | 79.17 | 5.612 | 2.718 | 1154.9 |
| RTX A6000, `73250fe3b` | Axiom v5 | 32.84 | 8.254 | 6.109 | 849.9 |
| RTX A6000, `73250fe3b` | Unified v15 | 44.35 | 12.471 | 8.588 | 1147.7 |

The L4 pair’s measured idle baselines were 26.745 W and 36.448 W. Subtracting idle narrows their observed energy difference from 1.227 to 0.009 J/update. These single-window observations support a workload-specific resource comparison. A claim about efficiency at comparable learned quality needs a quality observation on the same workload. The profiler also counts tensor values directly under optimizer-state keys. Nested buffers can escape that accounting. [L4 measurements](../studies/axiom-v4-l4-energy-benchmark.json) · [RTX A6000 measurements](../studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json) · [Phase 2 measurements](../studies/law4-phase2-energy-benchmark.json)

## Which energy reaches confirmed quality?

The audit scans compact Forge technique receipts and scientific readouts for `fl_law5_energy_action_frontier`. Twelve publications reduce to eleven distinct result payloads. Two views publish the same Unified v17 RTX A6000 measurement. Eight rows have an original numerical PASS with five passing terminal checks and a hardware counter at the reported sustained checkpoint, update 292. The other three rows retain their original numerical FAIL and have no measured energy to sustained quality. All eleven have `idle_power_watts: null`. The recorded counter covers the combined task, including its first 100 interleaved Conv64 updates. None of the compact rows reports the isolated Conv64 J/update required by the hardware profile. [Task and hardware budgets](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [A6000 readout](../records/readout-48782dd838eebf6031607db8.json) · [L4 receipt](../technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json)

For example, the L4 Unified v17 receipt `f17ba30d` contains **1057.247 gross J at update 292**. It passes the declared base quality and optimizer-state gates. The existing optional energy helper also returns PASS on those exact inputs. The adapter passes the whole-task summary, and the helper skips the Conv ceiling when the per-arm value is absent. Its missing baseline leaves the physical comparison outside the strict cohort contract. Across the standalone profiler publications, 83 non-null grid or ring energy-to-sustained values equal whole-run mean J/update times the first sustained step. The summaries provide no counter at that checkpoint. These estimates cannot substitute for the missing direct measurement in a gate. [L4 receipt](../technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json) · [Energy helper](../../../experiments/forge/aligned_laws_adapter.py) · [Profiler calculation](../../../experiments/law4_optimizer_profiler.py)

## Reproduction and next measurement

Run from the checkout root. The JSON identifies every source file by SHA-256, each frontier row by recipe revision and compatibility key, and each R256 comparison by workload, hardware and executable source. It reads committed evidence and launches no training.

```sh
python -m experiments.forge.law5_hardware_audit > /tmp/law5-hardware.json
python -m pytest -q tests/test_law5_hardware_audit.py
```

For a prospective comparison, retain a pre-run idle baseline and device-identity and contention observations over the measured window. Bound the Conv64 arm with its own synchronized counter and update count, include nested optimizer-state storage, and preserve a separately metered trajectory through the quality confirmation checkpoint. Score absent measurements as incomplete. Test the resulting evaluator with a cheap collapsed update and with a costly run that reaches quality. Both distinguish the two demands before ranking recipes. [Capability definitions](../../../configs/forge/capabilities.json) · [Published experiment](../experiments/fl_law5_energy_action_frontier.md)
