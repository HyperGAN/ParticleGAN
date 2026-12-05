# How much does a real CPU optimizer step cost?

The public PyTorch Adam generator optimizer in `recipe-prior-refactor-r1r2-v1` passed all four resource limits in all three measured blocks. Its update used **58–59% of the CPU time** spent computing the loss and gradient for the same examples. Live optimizer tensors occupied **8.00024 bytes per parameter**. The additional CPU tensor allocation peaked at **8.00073 bytes per parameter**. The frozen maximum for each memory measure was 8.1. [Frozen protocol](protocol.md) · [Study readout](../records/readout-f3aa7e8cff325108314bc87a.json) · [Actual-training GIF](../../../docs/media/cpu_update_overhead/goal.gif)

| Last update in block | Forward and backward, median CPU µs | Optimizer, median CPU µs | Optimizer / forward and backward | Optimizer dense multiply FLOPs | Population MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 186.97 | 109.79 | 0.587 | 0 | 0.5053 |
| 20 | 191.74 | 111.30 | 0.580 | 0 | 0.3898 |
| 28 | 191.35 | 112.85 | 0.590 | 0 | 0.3107 |

The host trains a bias-free FP32 layer with 16,384 weights on batches of 128 Gaussian inputs and their shifted linear targets. Population error fell from 0.9021 to 0.3107. Each public factory update changed the weights. The forward and weight backward require 8,388,608 dense multiply FLOPs per update. Adam used elementwise operations. The six absolute median timings above came from three paired blocks of eight ordinary updates on one Ryzen 9 5900X thread. A separate replay of the last gradient in each block measured CPU tensor allocation events and kernel shapes. The 28-step study used 2.33 worker seconds under its 120-second cap. [Metrics, source and artifact identities](receipt.json)

## Can extra work escape the gates?

Three controls restored the same pre-update weights, Adam moments and gradient from update 28. Every control reproduced the full ordinary post-update model and Adam state. For the nested control, the comparison removes only the deliberately inserted storage after measuring it.

| Intervention during measurement | Targeted observed value | Gate |
| --- | ---: | --- |
| Discard eight square matrix products | 33,554,432 extra FLOPs, 4× one forward and backward | ≤ 1× |
| Allocate and release four extra weights of scratch space | 16.0000 additional peak bytes per parameter | ≤ 8.1 |
| Store a four-weight buffer and an alias inside nested optimizer state | 24.00024 resident bytes per parameter | ≤ 8.1 |

The third intervention adds exactly 262,144 resident bytes. Counting the nested tensor and its strided alias separately would overstate that addition. The independent grader reads the allocator traces, reconstructs every live update and saved checkpoint from the bound recipe, and checks the cost observations against stored timings and tensor identities. A separate regrade repeated the nested control in a fresh optimizer on the original saved trajectory and recovered the same PASS. [Scorer and measurement code](../../../benchmarks/toy_audit/cpu_update_overhead.py) · [Independent grader](../../../experiments/forge/cpu_update_overhead.py)

## Scope and reproduction

This diagnostic isolates warmed update overhead for public plain PyTorch Adam generator components on this CPU dense workload. The factory uses the candidate's own optimizer settings. There is no sampled prior or critic in the task. Physical timings depend on the host and runtime. Matrix-product FLOPs cover the traced dense kernels. The allocator covers PyTorch CPU tensors and the state counter covers serialized optimizer tensor storage. High-resolution convolution, accelerator synchronization, library workspaces, cold-start cost, total process memory and full adversarial throughput require other cohorts. The study supplies a within-update cost comparison and gives no ranking across optimizer families. [Earlier hardware audit](../law5-hardware/README.md)

The first queue request was blocked before training because the 128-row task batch had not been forwarded to the recipe resource binding. The completed request bound the predeclared batch and used study source `013dd999b`. Its checkpoint, per-update timings, full allocator traces and raw standard output stay in the local attempt directory. [Study contract](../../../configs/forge/studies/r1r2-cpu-update-overhead-v1.json)

```sh
python -m experiments.forge plan recipe-prior-refactor-r1r2-v1 --study r1r2-cpu-update-overhead-v1
python -m experiments.forge --queue-root runs/step-forge run recipe-prior-refactor-r1r2-v1 --study r1r2-cpu-update-overhead-v1 --gpus cpu
tail -F runs/step-forge/events.jsonl
```
