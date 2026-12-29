"""Probe a paper hinge on d3. Example: probe.py standalone -> a new CSV."""

import argparse
import csv
import math
from pathlib import Path
import tempfile

import warp as wp


def reference(angle: float, rest: float, accumulated: float) -> tuple[float, float]:
    """Minimize Eq. 16 in radians. Example: (0, 0, 0) -> (0, 0)."""
    # Use an illustrative 30-degree yield angle and dimensionless H = 0.25.
    trial = angle - rest
    excess = abs(trial) - math.radians(30) - 0.25 * accumulated
    increment = math.copysign(max(excess, 0.0) / 1.25, trial)
    return rest + increment, accumulated + abs(increment)


def probe(backend: str, angle: float, rest: wp.array) -> float:
    """Get normalized resisting moment. Example: flat virgin hinge -> 0."""
    # Rotate the free vertex about a unit x-axis hinge.
    sine, cosine = math.sin(angle), math.cos(angle)
    points = wp.array([(0, 1, 0), (0, -cosine, -sine), (0, 0, 0), (1, 0, 0)],
                      dtype=wp.vec3)
    force = wp.zeros(4, dtype=wp.vec3)
    if backend == "standalone":
        from standalone import forces
        wp.launch(forces, dim=1, inputs=[points, force])
    else:
        from newton_neural._src.nedo.kernels import accumulate_bending_force
        indices = wp.array([[0, 1, 2, 3]], dtype=wp.int32)
        properties = wp.array([[1.0, 0.0]], dtype=wp.float32)
        inputs = [1 / 300, points, points, indices, rest,
                  wp.ones(1, dtype=wp.float32), properties, force]
        wp.launch(accumulate_bending_force, dim=1, inputs=inputs)
    # Project the reaction onto the tangent of the rotating vertex.
    _, fy, fz = force.numpy()[1]
    return float(cosine * fz - sine * fy)


def sweep(backend: str, peak: int):
    """Generate prescribed paths. Example: peak 15 -> 31 sampled states."""
    # Keep independent reference and native state for each loading cycle.
    rest = wp.zeros(1, dtype=wp.float32)
    plastic = accumulated = 0.0
    for step in range(2 * peak + 1):
        degrees = peak - abs(peak - step)
        angle = math.radians(degrees)
        plastic, accumulated = reference(angle, plastic, accumulated)
        moment = probe(backend, angle, rest)
        if not math.isfinite(moment):
            raise FloatingPointError(f"Invalid force at {degrees} degrees")
        native = float(rest.numpy()[0]) if backend == "newton" else ""
        yield (peak, step, degrees, moment, angle, angle - plastic, native,
               plastic, accumulated)


def main() -> None:
    """Write a new trace. Example: probe.py newton -> newton.*/hinge.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("standalone", "newton"))
    backend = parser.parse_args().backend
    # This constitutive test needs no GPU or neural network.
    wp.init()
    wp.set_device("cpu")
    root = Path(__file__).resolve().parents[2] / "experiments/plasticity/results"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=backend + ".", dir=root))
    with (out / "hinge.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("peak_deg", "step", "angle_deg", "native_moment",
                         "elastic_moment", "eq16_moment", "native_rest_rad",
                         "eq16_rest_rad", "eq16_accumulated_rad"))
        for peak in (15, 30, 45, 90, 135):
            writer.writerows(sweep(backend, peak))
    print(out)


if __name__ == "__main__":
    main()
