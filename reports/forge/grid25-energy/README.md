# GPU joules to sustained 25-mode grid quality

The task meters one grid training workload on a display-disabled RTX A6000. See the [frozen quality, duration and energy bounds](protocol.md) and the [original two-workload hardware audit](../law5-hardware/README.md).

```sh
python -m experiments.forge plan unified-v16 --study unified-v16-grid25-energy
python -m experiments.forge run unified-v16 --study unified-v16-grid25-energy --gpus 1
```

Supply the physical index of an available RTX A6000 to the run command. A board with competing work or an unavailable counter yields a hardware eligibility decision.
