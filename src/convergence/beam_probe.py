"""Stage or launch one d3 cantilever probe.

Example: python beam_probe.py --level 2 writes a plan for 33 x 5 x 5 vertices.
Add --run after review to collect the rollout and free-end motion on d3.
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
NEDO = ROOT / "submodules/nedo"
BASE = NEDO / "examples/configs/beam-stiffness-ratio.yaml"
WEIGHTS = NEDO / "checkpoints/2026-12-05.pt"
RESULTS = ROOT / "experiments/convergence/results"


def arguments() -> argparse.Namespace:
    """Parse one case. Example: --level 4 --hz 240 yields level=4 and hz=240."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Restrict the grid to nested refinements and matched sample times.
    parser.add_argument("--level", type=int, choices=(1, 2, 4, 8, 16, 20), default=1)
    parser.add_argument("--hz", type=int, choices=(120, 240, 480, 960), default=120)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--young", type=float, default=10000.0)
    parser.add_argument("--contrast", type=float, default=100.0)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    values = (args.young, args.contrast, args.young * args.contrast)
    if args.iterations < 1 or not all(np.isfinite(v) and v > 0 for v in values):
        parser.error("Expected positive finite material values and iteration count.")
    return args


def configuration(args: argparse.Namespace) -> dict:
    """Build a fixed-size beam. Example: level 2 yields 32 x 4 x 4 cells."""
    plan = yaml.safe_load(BASE.read_text())
    plan["base_config"] = str(NEDO / "config.yaml")
    # Change both material definitions so band overrides remain consistent.
    scale = args.level
    plan["material"]["young_modulus"] = args.young
    plan["scene"].update(cells=[16 * scale, 2 * scale, 2 * scale],
                         cell_size=0.025 / scale,
                         band_young=[args.young, args.young * args.contrast])
    plan["physics"]["dt"] = 1 / args.hz
    plan["solver"]["iterations"] = args.iterations
    # Sample at 30 Hz for every step size, over the same two seconds.
    plan.update(steps=2 * args.hz, save_stride=args.hz // 30,
                check_stride=args.hz // 30)
    return plan


def trajectory(path: Path, level: int) -> np.ndarray:
    """Compute positive downward tip displacement. Example: rest -> [0 s, 0 mm]."""
    with np.load(path) as rollout:
        positions = rollout["positions"]
        times = rollout["times"]
    expected = (16 * level + 1) * (2 * level + 1) ** 2
    if positions.shape != (61, expected, 3) or not np.isfinite(positions).all():
        raise ValueError("Incomplete, nonfinite or unexpected beam trajectory")
    if not np.allclose(times, np.arange(61) / 30):
        raise ValueError("Mismatched physical sample times")
    # Use a material point shared by all meshes, identified at rest.
    target = [0.4, 0.025, 0.025]
    center = np.flatnonzero(np.isclose(positions[0], target, atol=1e-7).all(1))
    if len(center) != 1:
        raise ValueError("Missing or ambiguous free-end center")
    y = positions[:, center.item(), 1].astype(np.float64)
    return np.column_stack((times, 1000 * (y[0] - y)))


def execute(case: Path, level: int) -> None:
    """Run the upstream entry point. Example: case path -> case/tip.csv."""
    # Capture even partial logs in a case-specific directory.
    cmd = [sys.executable, str(NEDO / "infer.py"), "--config", str(case / "case.yaml"),
           "--weights", str(WEIGHTS), "--output", str(case / "stock")]
    with (case / "worker.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads((case / "stock/result.json").read_text())
    if result["status"] != "complete" or result["steps"] != result["total_steps"]:
        raise RuntimeError("Incomplete solver rollout")
    values = trajectory(case / "stock/rollout.npz", level)
    np.savetxt(case / "tip.csv", values, delimiter=",", comments="",
               header="time_s,downward_displacement_mm")


def main() -> None:
    """Create a unique case. Example: no arguments -> a YAML plan only."""
    args = arguments()
    if socket.gethostname().split(".")[0] != "d3":
        raise RuntimeError("Stage and run probes on d3.")
    # Never overwrite previous trials or trigger a sweep implicitly.
    RESULTS.mkdir(exist_ok=True, parents=True)
    case = Path(tempfile.mkdtemp(prefix=f"r{args.level}-", dir=RESULTS))
    (case / "case.yaml").write_text(yaml.safe_dump(configuration(args)))
    print(case, flush=True)
    if args.run:
        execute(case, args.level)


if __name__ == "__main__":
    main()
