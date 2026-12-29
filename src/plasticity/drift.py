"""Check unloaded motion. Example: drift.py -> drift.*/summary.csv."""

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

import strip
from strip import infer


def measure(network, contact: bool, tilt: float, iterations: int, out: Path,
            isolate: bool) -> tuple:
    """Test flat-start stability. Example: tilt 0 -> zero initial displacement."""
    solver = strip.solver_for(network, 20, 300, iterations, contact,
                              dat=contact or isolate, default_material=isolate and contact)
    rest = solver.model.rest
    state = infer.State(strip.folded(rest, tilt), torch.zeros_like(rest))
    control = infer.Control(rest[:0], rest[:0], rest[solver.model.pinned])
    history = [state.positions.clone()]
    # Include the first step, the first 0.1 seconds and the full release.
    frames = [0, 1, *range(5, 1201, 5)]
    for begin, end in zip(frames, frames[1:]):
        solver.step_many(state, [control] * (end - begin))
        history.append(state.positions.clone())
    pos = torch.stack(history).cpu().numpy()
    pinned = solver.model.pinned.cpu().numpy()
    errors = np.linalg.norm(pos - pos[0], axis=-1)
    local, tip = strip.analyze(pos, 20)
    np.savez(out / f"check_{contact}_{tilt}_{iterations}.npz", xyz=pos, frames=frames,
             local=local, tip=tip)
    return (contact, tilt, iterations, errors[1].max(), errors[:, pinned].max(),
            tip[1], tip[7], tip[-1], np.ptp(tip[-31:]))


@torch.no_grad()
def main() -> None:
    """Run unloaded controls. Example: invocation -> six diagnostic rows."""
    # Load exactly the same pretrained weights as the strip series.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolate", action="store_true")
    args = parser.parse_args()
    data = infer.inference_weights(infer.load_checkpoint(strip.REPO / "checkpoints/2026-12-05.pt"))
    network = infer.LearnedOptimizer(**data["config"]["network"]).cuda().eval()
    network.load_state_dict(data["network"])
    out = Path(tempfile.mkdtemp(prefix="drift.", dir=strip.ROOT / "experiments/plasticity/results"))
    print(out, flush=True)
    with (out / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("contact", "tilt_deg", "iterations", "first_move_m", "pin_drift_m",
                         "first_tip_deg", "tip_100ms_deg", "tip_4s_deg", "tail_range_deg"))
        cases = [(True, 0, 15), (False, 0, 15), (False, 0.001, 15),
                 (False, -0.001, 15), (False, 0, 60), (False, 135, 15)]
        if args.isolate:
            cases.append((True, 135, 15))
        for case in cases:
            row = measure(network, *case, out, args.isolate)
            print(row, flush=True)
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
