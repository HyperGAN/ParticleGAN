"""Sustained grid quality from clean generated samples, and joules at confirmation."""

import math

import numpy as np

SAMPLES = 4096
STEPS = 1000
CHECKS = 24
STREAK = 5
CEILING = 6000.0
SCHEDULE = [math.ceil(i * STEPS / CHECKS) for i in range(1, CHECKS + 1)]
CENTERS = np.array(
    [(x, y) for y in (-4, -2, 0, 2, 4) for x in (-4, -2, 0, 2, 4)], dtype=np.float64
)


def quality(samples):
    pts = np.asarray(samples, dtype=np.float64)
    if pts.shape != (SAMPLES, 2):
        raise ValueError("expected one 4096 by 2 clean grid observation")
    finite = np.isfinite(pts).all(axis=1)
    squared = ((pts[finite, None] - CENTERS[None]) ** 2).sum(axis=-1)
    nearest = squared.argmin(axis=1)
    good = squared[np.arange(len(nearest)), nearest] <= 0.28**2
    bins = np.bincount(nearest, minlength=25)
    high_bins = np.bincount(nearest[good], minlength=25)
    return {
        "finite_fraction": float(finite.mean()),
        "modes": int((high_bins >= SAMPLES // 100).sum()),
        "hq": int(high_bins.sum()) / SAMPLES,
        "mass_tv": float(0.5 * abs(bins / SAMPLES - 1 / 25).sum()),
    }


def passes(q):
    return (
        q["finite_fraction"] == 1
        and q["modes"] == 25
        and q["hq"] >= 0.9
        and q["mass_tv"] <= 0.12
    )


def confirmation(curve):
    if [p["step"] for p in curve] != SCHEDULE:
        raise ValueError("quality observations differ from the frozen schedule")
    streak = 0
    for point in reversed(curve):
        if not passes(point):
            break
        streak += 1
    return len(curve) - streak + STREAK - 1 if streak >= STREAK else None


def result(curve, meter, idle_w):
    index = confirmation(curve)
    if index is None:
        return {
            "sustained_quality": 0,
            "confirmation_step": None,
            "gross_joules_to_quality": None,
            "dynamic_joules_to_quality": None,
        }
    start, confirmed = meter["start"], meter["checkpoints"][index]
    gross = (confirmed["millijoules"] - start["millijoules"]) / 1000
    dynamic = gross - (confirmed["seconds"] - start["seconds"]) * idle_w
    return {
        "sustained_quality": 1,
        "confirmation_step": curve[index]["step"],
        "gross_joules_to_quality": gross,
        "dynamic_joules_to_quality": dynamic,
    }


def controls():
    good = quality(np.resize(CENTERS, (SAMPLES, 2)))
    collapsed = quality(np.zeros((SAMPLES, 2)))

    def score(bad_indices, joules):
        curve = [
            dict(collapsed if i in bad_indices else good, step=step)
            for i, step in enumerate(SCHEDULE)
        ]
        ticks = [
            {"millijoules": round((i + 1) * joules * 1000), "seconds": i + 1}
            for i in range(CHECKS)
        ]
        return result(
            curve, {"start": {"millijoules": 0, "seconds": 0}, "checkpoints": ticks}, 10
        )

    return {
        "cheap_correct": score([], 600),
        "expensive_correct": score([], 1300),
        "cheap_collapsed": score(range(CHECKS), 10),
        "relapse": score([17], 600),
        "late_acquisition": score(range(18), 600),
    }
