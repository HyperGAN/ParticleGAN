# GPU joules to sustained 25-mode grid quality

The task meters one grid training workload on a display-disabled RTX A6000. See the [frozen quality, duration and energy bounds](protocol.md) and the [original two-workload hardware audit](../law5-hardware/README.md).

```sh
python -m experiments.forge plan unified-v16 --study unified-v16-grid25-energy
python -m experiments.forge run unified-v16 --study unified-v16-grid25-energy --gpus 1
```

Supply the physical index of an available RTX A6000 to the run command. A board with competing work or an unavailable counter yields a hardware eligibility decision.

## Physical result

**Unified v16 passed the physical task.** Its generator first met all grid-quality bounds at update 125 and stayed above them at all 22 remaining observations including that one. The fifth consecutive pass at update 292 cost **1,297.434 gross GPU J** against 6,000 J. The same interval used **397.752 idle-subtracted J**. At update 1,000 the clean samples covered 25 of 25 modes with precision 0.9976 and mass TV 0.0307. Every model and prior optimizer completed its 1,000 updates. [Physical receipt and worker ledger](physical-receipt.json) · [Actual CUDA training GIF](../../../docs/media/grid25_energy_to_quality/cuda-quality.gif)

The NVML accumulator advanced 141.388 J in 2.065 idle seconds, giving 68.468 W. Training and scheduled evaluation took 13.140 seconds to the confirmation reading. All 24 readings came from the same board. Its 257 occupancy checks observed only the training process using its engines. The largest sampling gap was 0.219 seconds. A second invocation of the independent grader read the original sample tensors, checkpoint, GIF and raw meter trace and recovered the recorded PASS. The result describes one monitored RTX A6000 and one recipe.

The five workers consumed 177.032 of the aggregate 240 seconds, leaving 62.968 seconds unused. The final worker consumed 66.014 seconds. It ran under an additional 114-second watchdog including planning and submission. Four earlier workers encountered a competing workload. Their partial curves have no physical energy grade. Forge retains both BLOCKED attempts and the PASS on the final candidate revision. Its automatic study-decision reducer marks that multi-attempt binding **incomplete** because the same task ID appears three times. The individual independent grades remain visible in the [concluded Forge readout](../records/readout-446b86aa7d1e5e7b7dee4c02.json).

## Quality and hardware controls

The registered GPU worker found competing work and returned **BLOCKED** before training. Its attempt identity and raw and graded hashes are preserved. A separately labelled CPU run used the same public recipe, seed and grid, made 1,000 generator, critic and prior updates, and captured 24 actual clean panels. Independent replay of every panel confirmed sustained quality at update 292. At update 1,000 it covered 25/25 modes, with 0.9944 precision and mass TV 0.0336. Joules to quality are unmeasured for this CPU run. [Initial receipt](initial-receipt.json) · [Blocked Forge readout](../records/readout-b309ba05ac66211360ca3a85.json) · [CPU training GIF](../../../docs/media/grid25_energy_to_quality/cpu-quality.gif)

With a fixed, correct set of grid samples, counter fixtures that register 3,000 and 6,500 gross J at confirmation produce PASS and FAIL respectively at the 6,000 J bound. Zero-cost collapsed or nonpersistent quality cannot earn a pass. A late relapse in an otherwise correct curve moves the confirmation to update 959, where the controlled reading is 13,800 J. Missing or stationary counters, reversed timestamps, foreign activity and a contaminated idle period all exercise measurement rejection. These controlled inputs exercise the grader. [Executable controls](../../../tests/test_grid_energy_quality.py)

To reproduce the unmetered quality illustration without a GPU, use the project Python environment from the repository root and follow the observation log.

```sh
mkdir -p runs/grid-energy-cpu
OMP_NUM_THREADS=1 python -u - <<'PY' > runs/grid-energy-cpu/stdout.log 2>&1
from pathlib import Path
import torch
from experiments.forge.contracts import read_json
from experiments.forge.grid_energy import TASK, trajectory
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
request = {"candidate": read_json("configs/forge/ideas/unified-v16.json"),
           "protocol": read_json("configs/forge/protocols/screening.json")}
task = read_json("configs/forge/tasks/" + TASK + ".json")
trajectory(request, task, Path("runs/grid-energy-cpu"), "cpu")
PY
tail -f runs/grid-energy-cpu/stdout.log
```

## Additional hardware attempts

A second worker acquired a clear board, trained and published 13 clean quality observations through update 542. That panel had 25 modes, precision 0.9897 and mass TV 0.0451. The outer telemetry recorded update 584 before the occupancy guard stopped the run. It never produced the complete terminal streak and physical meter trace required for an energy grade. Another worker subsequently rejected active foreign work before training. Each attempt has its own frozen request, log digest and **BLOCKED** grade. [Interrupted run](../records/readout-15d5f7c349076aaaa908c041.json) · [Original admission readout](archive/admission-readout-446b86aa7d1e5e7b7dee4c02.json) · [Attempt identities and scored endpoints](hardware-retries.json)

One further worker published 23 quality scores through update 959. The outer telemetry reached update 1,000, but competing work invalidated the window before the final score was published. The complete worker ledger records the later eligible attempt separately. The archived admission readout retains its original bytes from commit `20d57eb64`. [Five-worker ledger](physical-receipt.json)
