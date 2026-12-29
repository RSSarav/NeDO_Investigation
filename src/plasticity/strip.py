"""Run standalone NeDO on a folded sheet. Example: strip.py -> strip.*/summary.csv."""

import argparse
import csv
from dataclasses import replace
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

import infer

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "submodules/nedo"


def mesh(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the flat sheet. Example: n=10 -> 55 vertices and 80 faces."""
    # Number vertices across the width first.
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, n + 1),
                       np.linspace(-0.02, 0.02, 2 * n // 5 + 1), indexing="ij")
    xyz = np.stack((x, y, np.zeros_like(x)), -1).reshape(-1, 3)
    ids = np.arange(x.size).reshape(x.shape)
    a, b = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel()
    tri = np.concatenate((np.stack((a, b, b + 1), 1), np.stack((a, b + 1, a + 1), 1)))
    return (torch.tensor(xyz, dtype=torch.float32, device="cuda"),
            torch.tensor(tri, dtype=torch.long, device="cuda"))


def solver_for(network, n: int, hz: int, count: int, contact=True, dat=True,
               default_material=False):
    """Build a clamped sheet. Example: 20, 300, 15 -> 5 mm mesh solver."""
    cfg = infer.load_config(REPO / "config.yaml")
    # Left half stays fixed. No gripper or gravity acts on the right half.
    rest, faces = mesh(n)
    physics = replace(cfg.physics, dt=1 / hz, gravity=0.0, damping_rate=12.0,
                      body_contact_stiffness=0.0, cloth_contact_radius=0.0003)
    if not contact:
        physics = replace(physics, cloth_contact_stiffness=0.0)
    material = replace(cfg.material, density=0.08, tri_ke=50.0, tri_ka=50.0,
                       edge_ke=0.001, friction=0.0)
    if default_material:
        material = cfg.material
    model = infer.ModelBuilder(rest, faces, pinned=rest[:, 0] <= 0).build(material, physics)
    options = replace(cfg.solver, iterations=count, query_radius=0.001, dat=dat)
    return infer.Solver(model, network, faces[:0], config=options)


def folded(rest: torch.Tensor, peak: float) -> torch.Tensor:
    """Prescribe the crease. Example: 90° -> free half vertical."""
    # A rigid rotation preserves lengths on each half.
    pos = rest.clone()
    free = rest[:, 0] > 0
    pos[free, 0] *= math.cos(math.radians(peak))
    pos[free, 2] = rest[free, 0] * math.sin(math.radians(peak))
    return pos


def record(solver, peak: int, hz: int) -> tuple[np.ndarray, np.ndarray]:
    """Free the right half. Example: 300 Hz -> 241 snapshots over four seconds."""
    rest = solver.model.rest
    state = infer.State(folded(rest, peak), torch.zeros_like(rest))
    empty = rest[:0]
    control = infer.Control(empty, empty, rest[solver.model.pinned])
    positions = [state.positions.clone()]
    speeds = [state.velocity.norm(dim=1).max()]
    # Sample snapshots at 60 Hz, keeping every solver iteration native.
    for _ in range(240):
        solver.step_many(state, [control] * (hz // 60))
        positions.append(state.positions.clone())
        speeds.append(state.velocity.norm(dim=1).max())
    return torch.stack(positions).cpu().numpy(), torch.stack(speeds).cpu().numpy()


def analyze(pos: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Measure local and tip rotations. Example: flat sheet -> two zeros."""
    grid = pos.reshape(len(pos), n + 1, -1, 3)
    # Average over the width to suppress edge ripple.
    rel = (grid - grid[:, n // 2:n // 2 + 1]).mean(axis=2)
    angles = np.degrees(np.arctan2(rel[:, :, 2], rel[:, :, 0]))
    return angles[:, n // 2 + 1], angles[:, -1]


def run_case(out: Path, network, n: int, hz: int, count: int, peak: int) -> tuple:
    """Store a single release. Example: 20, 300, 15, 90 -> mesh NPZ and metrics."""
    solver = solver_for(network, n, hz, count)
    positions, speeds = record(solver, peak, hz)
    if not np.isfinite(positions).all() or not np.isfinite(speeds).all():
        raise FloatingPointError("Invalid state")
    local, tip = analyze(positions, n)
    # Include the true 3D geometry for the recording.
    np.savez(out / f"mesh_{n}_{hz}_{count}_{peak}.npz", xyz=positions,
             faces=solver.model.faces.cpu().numpy(), local=local, tip=tip, speed=speeds)
    return (n, hz, count, peak, local[-1], tip[-1], np.ptp(tip[-31:]), max(speeds[-31:]))


@torch.no_grad()
def main() -> None:
    """Run free releases. Example: one invocation -> fresh summary and mesh files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    data = infer.inference_weights(infer.load_checkpoint(REPO / "checkpoints/2026-12-05.pt"))
    network = infer.LearnedOptimizer(**data["config"]["network"]).cuda().eval()
    network.load_state_dict(data["network"])
    out = Path(tempfile.mkdtemp(prefix="strip.", dir=ROOT / "experiments/plasticity/results"))
    print(out, flush=True)
    with (out / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("n", "hz", "iterations", "peak", "local_deg", "tip_deg",
                         "tail_range_deg", "tail_speed_m_s"))
        # Isolate one numerical parameter at a time at the highest fold.
        cases = [(20, 300, 15, peak) for peak in (15, 30, 45, 90, 135)]
        cases.extend([(20, 600, 15, 135), (20, 600, 30, 135),
                      (20, 600, 60, 135), (10, 300, 15, 135), (40, 300, 15, 135)])
        if args.controls:
            cases = [(20, 300, 15, peak) for peak in (0, -15, -135, 135)]
        for case in cases:
            row = run_case(out, network, *case)
            print(row, flush=True)
            writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
