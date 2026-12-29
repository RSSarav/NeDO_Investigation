"""Simulate a fold and free release. Example: release.py -> release.*/summary.csv."""

import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "experiments/plasticity/results"
PEAKS = (15, 30, 45, 90, 135)
NATIVE = ("standalone", "newton")
LENGTH, WIDTH, DENSITY = 0.05, 0.04, 0.08
INERTIA = DENSITY * LENGTH * WIDTH * LENGTH**2 / 3
STIFFNESS = 0.001 * WIDTH
DAMPING = 2 * math.sqrt(INERTIA * STIFFNESS)


def load_curve(name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read a native torque trace. Example: newton -> angle, moment, error."""
    # Check repeatability on matching loading and unloading angles.
    path, = ROOT.glob(f"{name}.*/hinge.csv")
    data = np.genfromtxt(path, delimiter=",", names=True)
    errors = abs(data["native_moment"] - data["elastic_moment"])
    gaps = []
    for peak in PEAKS:
        part = data[data["peak_deg"] == peak]
        torque = part["native_moment"]
        gaps.append(float(np.max(abs(torque[:peak + 1] - torque[peak:][::-1]))))
    if errors.max() > 1e-4 or max(gaps) > 1e-4:
        raise ValueError("Native torque has history or deviates from elasticity")
    stats = dict(source=str(path.relative_to(ROOT)), rows=len(data),
                 max_error=float(errors.max()), max_gap=max(gaps))
    return np.radians(part["angle_deg"][:136]), torque[:136], stats


def step_law(theta: float, rest: float, total: float, curve) -> tuple:
    """Compute normalized moment. Example: Eq. 16, 90° virgin -> 48° rest."""
    if curve is not None:
        # Interpolate measured native torques only within the sampled range.
        x, y = curve
        if not 0 <= theta <= x[-1]:
            raise ValueError("Native angle exceeds probe range")
        return float(np.interp(theta, x, y)), 0.0, 0.0
    # Update accumulated plastic rotation once per physical step.
    strain = theta - rest
    excess = abs(strain) - math.radians(30) - 0.25 * total
    delta = math.copysign(max(excess, 0.0) / 1.25, strain)
    return strain - delta, rest + delta, total + abs(delta)


def simulate(peak: int, hz: int, hold: float, curve) -> np.ndarray:
    """Fold and unload. Example: peak 90, 300 Hz, 0.25 s -> 976 states."""
    release = round(hz * (1 + hold))
    theta = omega = moment = rest = total = 0.0
    rows = []
    for step in range(release + 2 * hz + 1):
        if step <= release:
            # Smooth displacement control stops before the clamp is lifted.
            phase = min(step / hz, 1.0)
            theta = math.radians(peak) * (1 - math.cos(math.pi * phase)) / 2
        else:
            # Free motion with no external torque via symplectic Euler.
            omega -= (moment + DAMPING * omega) / (INERTIA * hz)
            theta += omega / hz
        normalized, rest, total = step_law(theta, rest, total, curve)
        moment = normalized * STIFFNESS
        # Angular speed and kinetic energy are recorded only during free motion.
        rows.append((step / hz, math.degrees(theta), math.degrees(rest),
                     math.degrees(total), moment, float(step > release),
                     omega if step > release else math.nan))
    return np.array(rows)


def summarize(trace: np.ndarray, hz: int, target: float) -> tuple:
    """Validate settling. Example: stationary final 0.5 s -> zero drift."""
    tail = trace[-(hz // 2 + 1):]
    # The ratio of kinetic energies equals the ratio of squared speeds.
    ratio = (tail[:, 6]**2).max() / np.nanmax(trace[:, 6]**2)
    drift = np.ptp(tail[:, 1])
    if not (ratio < 1e-4 and drift < 0.5 and abs(trace[-1, 1] - target) < 1):
        raise ValueError("Unsettled or unexpected unloaded angle")
    return trace[-1, 1], trace[-1, 2], drift, ratio


def write_runs(out: Path, name: str, curve, writer) -> None:
    """Save the parameter sweep. Example: standalone -> 20 traces."""
    for peak in PEAKS:
        # The hardening law has a closed-form rest angle for monotonic loading.
        target = max(peak - 30, 0) / 1.25 if curve is None else 0
        for hz in (300, 600):
            for hold in (0.25, 0.5):
                trace = simulate(peak, hz, hold, curve)
                path = out / f"{name}_{peak}_{hz}_{hold}.csv"
                np.savetxt(path, trace, delimiter=",", comments="",
                           header="s,angle_deg,rest_deg,accum_deg,moment_Nm,free,free_rad_s")
                writer.writerow((name, peak, hz, hold, target, *summarize(trace, hz, target)))


def main() -> None:
    """Save a fresh release suite. Example: two native CSVs -> 60 traces."""
    out = Path(tempfile.mkdtemp(prefix="release.", dir=ROOT))
    print(out, flush=True)
    stats = {}
    with (out / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("law", "peak_deg", "hz", "hold_s", "expected_deg",
                         "final_deg", "rest_deg", "drift_deg", "kinetic_ratio"))
        # Use the same panel mechanics for all three laws.
        for name in NATIVE:
            x, y, stats[name] = load_curve(name)
            write_runs(out, name, (x, y), writer)
        write_runs(out, "eq16", None, writer)
    (out / "probe.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
