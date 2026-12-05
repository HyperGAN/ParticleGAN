"""Observe a warmed CPU optimizer on the exact gradients of a public training trajectory."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math
import platform
from pathlib import Path
from statistics import median
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.profiler import profile, ProfilerActivity, record_function

from particlegan import init
from experiments.forge.contracts import file_hash
from experiments.forge.state import state_digest

WIDTH = 128
PARAMS = WIDTH ** 2
CHECKS = (12, 20, 28)
WARMUP = 4
BLOCK = 8
SCOPE = "profiled public optimizer application"
CONTROLS = ("extra_mm", "temporary", "nested")
LIMITS = {"optimizer_cpu_ratio": 1., "dense_mm_ratio": 1.,
          "peak_extra_bytes_per_param": 8.1, "optimizer_state_bytes_per_param": 8.1}


def build(recipe):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = nn.Linear(WIDTH, WIDTH, bias=False, device="cpu", dtype=torch.float32)
        init.deterministic_orthogonal_(model, seed=0)
        constructor_rng = torch.random.get_rng_state()
    opt = recipe.make_generator_optimizer(model)
    if type(opt) is not torch.optim.Adam:
        raise ValueError("this CPU allocator and kernel protocol supports the public PyTorch Adam component")
    return model, opt, constructor_rng


def population_error(weight):
    reference = 0.75 * torch.eye(WIDTH, dtype=torch.float64).roll(1, dims=1).T
    return float((weight.detach().double() - reference).square().sum() / WIDTH)


def resident_bytes(state, parameter):
    """Count underlying storages once, including views inside nested serialized state."""
    storages = {parameter.untyped_storage().data_ptr()}

    def visit(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            if value.device.type != "cpu":
                raise ValueError("only CPU state is measurable by this profile")
            if storage.data_ptr() not in storages:
                storages.add(storage.data_ptr())
                return storage.nbytes()
        elif isinstance(value, Mapping):
            return sum(visit(child) for child in value.values())
        elif isinstance(value, (tuple, list)):
            return sum(visit(child) for child in value)
        return 0

    return visit(state)


def parse_trace(path):
    events = json.loads(Path(path).read_bytes())["traceEvents"]
    [window] = [e for e in events if e.get("name") == SCOPE and e.get("ph") == "X"]
    start, end = window["ts"], window["ts"] + window["dur"]
    scoped = [e for e in events if e.get("pid") == window["pid"] and e.get("tid") == window["tid"]
              and start <= e.get("ts", -1) <= end]
    if sum(e.get("name") == "Optimizer.step#Adam.step" for e in scoped) != 1:
        raise ValueError("one physical public Adam step in the measured interval is required")
    memories = sorted((e for e in scoped if e.get("name") == "[memory]"), key=lambda e: e["ts"])
    if not memories or any(e["args"]["Device Type"] != 0 for e in memories):
        raise ValueError("CPU tensor allocator events required")
    live = peak = flops = 0
    for event in memories:
        live += event["args"]["Bytes"]
        peak = max(peak, live)
    for event in scoped:
        if event.get("cat") == "cpu_op" and event["name"] in ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"):
            dims = event["args"]["Input Dims"]
            left, right = dims[1:3] if "add" in event["name"] else dims[:2]
            if left[-1] != right[-2] or left[:-2] != right[:-2]:
                raise ValueError("inconsistent matrix operand dimensions")
            flops += 2 * math.prod(left) * right[-1]
    return {"peak_extra_bytes": peak, "dense_mm_flops": flops, "allocator_events": len(memories)}


def snapshot(model, opt, data_rng, constructor_rng, step):
    return {"step": step, "model": deepcopy(model.state_dict()), "optimizer": deepcopy(opt.state_dict()),
            "gradient": model.weight.grad.clone(), "data_rng": data_rng.get_state(), "constructor_rng": constructor_rng}


def profile_step(recipe, saved, path, control=None):
    model, opt, _ = build(recipe)
    model.load_state_dict(saved["model"])
    opt.load_state_dict(deepcopy(saved["optimizer"]))
    parameter = model.weight
    parameter.grad = saved["gradient"].clone()
    if control == "nested":
        buf = torch.zeros(4 * PARAMS)
        opt.state[parameter]["measurement_control"] = [{"buffer": buf}, (buf[::2],)]
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as meter:
        with record_function(SCOPE), torch.no_grad():
            if control == "extra_mm":
                for _ in range(8):
                    _product = parameter @ parameter
                    del _product
            if control == "temporary":
                scratch = torch.ones(4 * PARAMS)
                del scratch
            opt.step()
    meter.export_chrome_trace(str(path))
    metrics = parse_trace(path)
    metrics["resident_bytes"] = resident_bytes(opt.state_dict(), parameter)
    if control == "nested":
        del opt.state[parameter]["measurement_control"]
    metrics.update(model_hash=state_digest(model.state_dict()), optimizer_hash=state_digest(opt.state_dict()))
    return metrics


def observe(recipe, output=None):
    """The independent evaluator can replay all updates without profiling or timing claims."""
    model, opt, constructor_rng = build(recipe)
    data_rng = torch.Generator().manual_seed(0)
    checkpoints, timings, summaries, profiles = {}, [], [], {}
    initial_hash = state_digest(model.state_dict())
    initial_error = population_error(model.weight)
    for step in range(1, CHECKS[-1] + 1):
        x = torch.randn((WIDTH, WIDTH), generator=data_rng)
        y = x.roll(1, dims=1) * 0.75
        opt.zero_grad(set_to_none=True)
        before_hash = state_digest(model.state_dict())
        wall0, cpu0 = time.perf_counter_ns(), time.thread_time_ns()
        F.mse_loss(model(x), y).backward()
        forward_cpu, forward_wall = time.thread_time_ns() - cpu0, time.perf_counter_ns() - wall0
        if step in CHECKS:
            checkpoints[step] = snapshot(model, opt, data_rng, constructor_rng, step)
        wall0, cpu0 = time.perf_counter_ns(), time.thread_time_ns()
        opt.step()
        opt_cpu, opt_wall = time.thread_time_ns() - cpu0, time.perf_counter_ns() - wall0
        after_hash = state_digest(model.state_dict())
        if before_hash == after_hash or not torch.isfinite(model.weight).all():
            raise ValueError(f"step {step} failed the changed, finite weights eligibility check")
        if step > WARMUP:
            timings.append([forward_cpu, opt_cpu, forward_wall, opt_wall])
        if step in CHECKS:
            summary = {"step": step, "model_hash": after_hash, "optimizer_hash": state_digest(opt.state_dict()),
                       "population_mse": population_error(model.weight), "state_bytes": resident_bytes(opt.state_dict(), model.weight)}
            summaries.append(summary)
            if output is not None:
                for variant in (("actual", *CONTROLS) if step == CHECKS[-1] else ("actual",)):
                    key = f"{step}-{variant}"
                    profiles[key] = profile_step(recipe, checkpoints[step], output / (key + ".json"),
                                                 None if variant == "actual" else variant)
                print(json.dumps({"step": step, **summary}), flush=True)
    terminal = {"model": model.state_dict(), "optimizer": opt.state_dict(), "data_rng": data_rng.get_state(),
                "constructor_rng": constructor_rng}
    return {"checkpoints": checkpoints, "terminal": terminal, "timings_ns": timings, "profiles": profiles,
            "summaries": summaries, "initial_hash": initial_hash, "initial_error": initial_error}


def metrics(saved, traces):
    observations = []
    if (len(saved["timings_ns"]) != BLOCK * len(CHECKS) or any(len(row) != 4 or
        any(type(ns) != int or ns <= 0 for ns in row) for row in saved["timings_ns"])):
        raise ValueError("all positive thread and wall timings for 24 updates required")
    for index, step in enumerate(CHECKS):
        times = saved["timings_ns"][index * BLOCK:(index + 1) * BLOCK]
        profile_data = traces[f"{step}-actual"]
        timing = [median(col) for col in zip(*times)]
        summary = saved["summaries"][index]
        observations.append({"step": step, "optimizer_cpu_ratio": timing[1] / timing[0],
                "dense_mm_ratio": profile_data["dense_mm_flops"] / (4 * WIDTH ** 3),
                "peak_extra_bytes_per_param": profile_data["peak_extra_bytes"] / PARAMS,
                "optimizer_state_bytes_per_param": summary["state_bytes"] / PARAMS,
                "forward_backward_cpu_us": timing[0] / 1000, "optimizer_cpu_us": timing[1] / 1000,
                "optimizer_wall_us": timing[3] / 1000, "forward_backward_wall_us": timing[2] / 1000,
                "population_mse": summary["population_mse"]})
    return observations


def verify_profiles(saved, traces):
    for key, observed in traces.items():
        step, label = key.split("-")
        summary = saved["summaries"][CHECKS.index(int(step))]
        if any(observed[k] != summary[k] for k in ("model_hash", "optimizer_hash")):
            raise ValueError(f"profiling or the {label} control altered the trained state")
        extra = 4 * PARAMS * 4 if label == "nested" else 0
        if observed["resident_bytes"] != summary["state_bytes"] + extra:
            raise ValueError("nested storage identities or measured state bytes disagree")
    nominal = traces["28-actual"]
    compute, temp, nested = (traces["28-" + k] for k in CONTROLS)
    if (compute["dense_mm_flops"] - nominal["dense_mm_flops"] != 16 * WIDTH**3
            or compute["dense_mm_flops"] <= 4 * WIDTH**3
            or temp["peak_extra_bytes"] <= LIMITS["peak_extra_bytes_per_param"] * PARAMS
            or temp["peak_extra_bytes"] <= nominal["peak_extra_bytes"]
            or nested["resident_bytes"] <= LIMITS["optimizer_state_bytes_per_param"] * PARAMS):
        raise ValueError("controlled extra matrix work, peak allocation or resident storage was undetected")


def render(points, output):
    from benchmarks.toy_audit.api_run import render_gif
    frames = []
    for x in points:
        failed = [k for k, bound in LIMITS.items() if x[k] > bound]
        frames.append({"step": x["step"], "passed": not failed, "failed_bounds": failed, "metrics": {},
             "views": [{"kind": "bar", "title": "Actual resource use divided by its limit",
                        "samples": [x[k] / b for k, b in LIMITS.items()], "target": [1.] * 4,
                        "caption": "CPU time, matrix work, additional allocator peak, live optimizer state."},
                       {"kind": "bar", "title": "Learned population mean squared error",
                        "samples": [x["population_mse"]], "target": [0.], "caption": "Exact Gaussian linear regression error."}]})
    status = "PASS" if all(row["passed"] for row in frames) else "FAIL"
    render_gif({"id": "cpu-update-overhead", "goal": "Can a real optimizer update fit its compute and tensor budgets?",
                "default_steps": CHECKS[-1]}, frames, output / "goal.gif", full_budget=True,
               requested_steps=CHECKS[-1], final_verdict=status)


def execute(recipe, output):
    saved = observe(recipe, output)
    verify_profiles(saved, saved["profiles"])
    points = metrics(saved, saved["profiles"])
    render(points, output)
    torch.save(saved, output / "measurement.pt")
    files = [key + ".json" for key in saved["profiles"]] + ["measurement.pt", "goal.gif"]
    cpu = next((x.partition(":")[2].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")), platform.machine())
    return {"observations": points, "live": points[-1], "profiles": saved["profiles"],
            "initial_error": saved["initial_error"], "runtime": {"cpu": cpu, "torch": str(torch.__version__),
            "threads": torch.get_num_threads(), "device": "cpu"}, "artifact_hashes": {f: file_hash(output / f) for f in files}}
