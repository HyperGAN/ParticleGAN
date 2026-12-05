"""Signed work in a two-player game, measured on common held-out function values."""

import math

import torch
from PIL import Image, ImageDraw

HOSTS = ("nash_overpowered_critic_ring16", "nash_overpowered_generator_ring16")
STEPS, WINDOW, PANEL = 32, 4, 256
THRESHOLDS = [
    ["min_signed_work_per_update", ">=", 1e-4],
    ["min_signed_work_share", ">=", 0.10],
    ["min_critic_influence_fraction", ">=", 0.05],
]
SCHEDULE = list(range(WINDOW, STEPS + 1, WINDOW))


def margin(logits):
    """Public D returns one logit per query; each column has an explicit role."""
    if logits.shape != (2, PANEL) or not logits.isfinite().all():
        raise ValueError("expected two finite panels of real and fake logits")
    return float(logits[0].double().mean() - logits[1].double().mean())


def extract(update):
    margins = [margin(update[k]) for k in ("before", "critic_only", "after")]
    return {"critic_work": margins[1] - margins[0], "generator_work": margins[1] - margins[2]}


def influence(before, after, muted):
    if any(x.shape != (PANEL, 2) or not x.isfinite().all() for x in (before, after, muted)):
        raise ValueError("expected three finite matched generator panels")
    move = float((after.double() - before.double()).square().mean().sqrt())
    delta = float((after.double() - muted.double()).square().mean().sqrt())
    return {
        "move_rms": move,
        "muted_difference_rms": delta,
        "movement_resolved": move >= 1e-7,
        "influence_fraction": delta / max(1e-7, move),
    }


def summarize(rows, fork):
    if len(rows) != WINDOW:
        raise ValueError("incomplete four-update window")
    dw, gw = ([row[key] for row in rows] for key in ("critic_work", "generator_work"))
    absolute = sum(abs(x) for x in dw + gw)
    signed = min(sum(dw), sum(gw))
    return {
        "critic_signed": sum(dw),
        "generator_signed": sum(gw),
        "total_absolute": absolute,
        "min_signed_work_per_update": signed / WINDOW,
        "min_signed_work_share": signed / absolute if absolute else 0.0,
        "min_critic_influence_fraction": fork["influence_fraction"],
    }


def observations(hosts):
    result = []
    for i, step in enumerate(SCHEDULE):
        point = {k: min(hosts[h][i][k] for h in HOSTS) for k, _, _ in THRESHOLDS}
        if any(not math.isfinite(x) for x in point.values()):
            raise ValueError("nonfinite balance metrics")
        result.append(dict(step=step, **point))
    return result


def controls():
    """Each control goes through the measured logit and response scorer."""
    z = torch.zeros((PANEL, 2))

    def scored(ds, gs, *, offset=0.0, mute_diff=1.0):
        rows = []
        for d, g in zip(ds, gs, strict=True):
            input_panels = {}
            for name, m in zip(("before", "critic_only", "after"), (0.0, d, d - g), strict=True):
                input_panels[name] = torch.stack(
                    (torch.full((PANEL,), m + offset), torch.full((PANEL,), offset))
                )
            rows.append(extract(input_panels))
        row = summarize(rows, influence(z, z + 1, z + 1 - mute_diff))
        return all(row[k] >= b for k, _, b in THRESHOLDS)

    unit, zero = [1.0] * WINDOW, [0.0] * WINDOW
    return {
        "balanced": scored(unit, unit),
        "frozen_critic": scored(zero, unit),
        "reversed_generator": scored(unit, [-1.0] * WINDOW),
        "dominance": scored([16.0] * WINDOW, unit),
        "oscillation": scored([1.0, -1.0, 1.0, -1.0], unit),
        "both_frozen": scored(zero, zero),
        "critic_independent": scored(unit, unit, mute_diff=0.0),
        "gauge_shift": scored(unit, unit, offset=64.0),
    }


def draw(rows, panels, path):
    frames = []
    for i, step in enumerate(SCHEDULE):
        image = Image.new("RGB", (650, 305), "white")
        pen = ImageDraw.Draw(image)
        pen.text(
            (12, 7),
            f"Two-player balance | unchanged public training | updates {step - WINDOW + 1}-{step}",
            fill="black",
        )
        for j, host in enumerate(HOSTS):
            x = 10 + 320 * j
            pen.text((x, 29), "Larger critic" if j == 0 else "Larger generator", fill="black")
            pen.rectangle((x, 48, x + 180, 228), outline="gray")
            points = panels[host][i]
            for pts, color in ((points["real"], "#AAAAAA"), (points["after_g"], "#146DA4")):
                for u, v in pts.tolist():
                    if abs(u) <= 8 and abs(v) <= 8:
                        a, b = x + 90 + u * 11.25, 138 - v * 11.25
                        pen.ellipse((a - 1, b - 1, a + 1, b + 1), fill=color)
            row = rows[host][i]
            pen.text(
                (x, 234),
                f"Signed work D {row['critic_signed']:.4g}  G {row['generator_signed']:.4g}",
                fill="black",
            )
            pen.text(
                (x, 251),
                f"Share {row['min_signed_work_share']:.3g}  influence {row['min_critic_influence_fraction']:.3g}",
                fill="black",
            )
        pen.text(
            (10, 278),
            "Blue: live G  Gray: held-out target  |  min share 0.10, influence 0.05, work/update 1e-4",
            fill="black",
        )
        frames.append(image)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=650, loop=0)
