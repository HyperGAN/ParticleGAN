"""Finite perturbation gains and realized output steps on paired, fixed queries."""
import numpy as np

ID = "functional_trust_trajectory"
WIDTHS = (64, 256)
IMPULSES = ("baseline", "gx-", "gx+", "gy-", "gy+", "d-", "d+")
WARMUP, HORIZON, QUERIES, EPSILON = 2, 8, 32, 0.001
THRESHOLDS = [
    ["peak_impulse_gain", "<=", 2.0], ["horizon_impulse_gain", "<=", 1.5],
    ["peak_realized_rms", "<=", 0.5], ["peak_realized_over_jvp", "<=", 2.0],
    ["min_player_peak_motion", ">=", 1e-6],
]


def rms(array, axis):
    return np.sqrt(np.mean(np.square(array), axis=axis))


def joint_norm(difference):
    generator_ms = np.square(difference[..., :2]).mean(axis=(-2, -1))
    critic_ms = np.square(difference[..., 2:]).mean(axis=-2)
    return np.sqrt((generator_ms[..., None] + critic_ms) / 2)


def score(outputs, jvp):
    outputs, jvp = np.asarray(outputs, dtype=np.float64), np.asarray(jvp, dtype=np.float64)
    if outputs.shape != (2, 7, 9, 32, 4) or jvp.shape != (2, 8, 32, 4):
        raise ValueError("incomplete paired trajectories, tangent schedule or query strata")
    if not np.isfinite(outputs).all() or not np.isfinite(jvp).all():
        raise ValueError("nonfinite function observation")
    separation = joint_norm(outputs[:, 1:] - outputs[:, :1])
    if np.min(separation[:, :, 0]) < 1e-8:
        raise ValueError("an injected direction has no measurable initial displacement")
    gain = separation / separation[:, :, :1]
    actual = np.diff(outputs[:, 0], axis=1)

    def player_norm(displacement):
        return np.concatenate([rms(displacement[..., :2], axis=(-1, -2))[..., None],
                               rms(displacement[..., 2:], axis=-2)], axis=-1)

    steps, tangent_norm = player_norm(actual), player_norm(jvp)
    ratio = steps / np.maximum(tangent_norm, 1e-10)
    observations = []
    for i in range(HORIZON):
        visited = slice(None, i + 1)
        observations.append({
            "step": WARMUP + i + 1, "peak_impulse_gain": float(gain[:, :, 1:i + 2].max()),
            "horizon_impulse_gain": float(gain[:, :, i + 1].max()),
            "peak_realized_rms": float(steps[:, visited].max()),
            "peak_realized_over_jvp": float(ratio[:, visited].max()),
            "min_player_peak_motion": float(steps[:, visited].max(axis=1).min()),
        })
    return observations, gain, steps, ratio


def failures(metrics):
    return [name for name, op, bound in THRESHOLDS
            if (metrics[name] > bound if op == "<=" else metrics[name] < bound)]


def controls():
    """Test the same numerical scorer on trajectories with known independent faults."""
    def fixture(shear=0.0):
        ref = np.arange(9, dtype=float)[None, None, :, None, None] * 0.01
        y = np.broadcast_to(ref, (2, 7, 9, 32, 4)).copy()
        v = np.full((2, 8, 32, 4), 0.01)
        matrix = np.array([[0.5, shear], [0., 0.5]])
        for arm, label in enumerate(IMPULSES[1:], start=1):
            coordinate = {"gx": 0, "gy": 1, "d": 2}[label[:-1]]
            impulse = EPSILON * np.eye(3)[coordinate] * (-1 if label.endswith("-") else 1)
            for t in range(9):
                y[:, arm, t, :, :2] += impulse[:2]
                y[:, arm, t, :, 2:] += impulse[2]
                if t == 7:
                    impulse[:] = 0  # shared terminal reset
                else:
                    impulse[:2] = matrix @ impulse[:2]
                    impulse[2] *= .5
        return y, v

    y, v = fixture()
    tests = {"stable": (y, v), "nonnormal": fixture(4)}
    rare = y.copy()
    rare[0, 1, 3, :, 3] += .02
    tests["rare_excursion"] = (rare, v)
    late = y.copy()
    late[0, 1, -1, :, 0] += 1.7 * EPSILON
    tests["partial_recovery"] = (late, v)
    large = y * 100
    tests["accurate_large_step"] = (large, v * 100)
    tests["underpredicted_step"] = (y, v * .1)
    frozen = y.copy()
    frozen[..., 2:] -= y[:, :1, ..., 2:]
    tests["frozen_critic"] = (frozen, v)
    return {name: failures(score(a, b)[0][-1]) for name, (a, b) in tests.items()}


EXPECTED_CONTROLS = {
    "stable": [], "nonnormal": ["peak_impulse_gain"], "rare_excursion": ["peak_impulse_gain"],
    "partial_recovery": ["horizon_impulse_gain"], "accurate_large_step": ["peak_realized_rms"],
    "underpredicted_step": ["peak_realized_over_jvp"], "frozen_critic": ["min_player_peak_motion"],
}
