"""Check first-step force imbalance. Example: residual.py -> residual.csv."""

import argparse
import csv

import numpy as np
import torch

import beam_probe as bp
import infer
import reference
import sweep


def ratio(level: int, young: float, it: int, network) -> float:
    """Compare residual to free-node weight. Example: exact balance -> zero."""
    args = argparse.Namespace(level=level, young=young, contrast=1, iterations=it, hz=120)
    solver, control, state = sweep.setup(bp.configuration(args), network)
    # Use the exact rest grid and the accepted GPU displacement in float64.
    x, cells = reference.mesh(level)
    shape, volume, inertia = reference.geometry(x, cells, 1 / 120)
    solver.step_many(state, [control], compute_last_energy=False)
    disp = (state.positions - solver.model.rest).cpu().numpy().astype(np.float64)
    gradient, _, _ = reference.forces(x + disp, cells, shape,
                                      np.full(len(cells), volume),
                                      young / 2.6, young * 0.3 / 0.52)
    weight = inertia * 9.81 / 120**2
    residual = gradient + inertia * disp
    residual[:, 1] += weight[:, 0]
    free = x[:, 0] > 0
    return np.linalg.norm(residual[free]) / np.linalg.norm(weight[free])


@torch.no_grad()
def main() -> None:
    """Check two materials on three grids. Example: 18 data rows plus header."""
    # Reuse weights but start every single-step experiment from rest.
    sweep.idle_check()
    data = infer.inference_weights(infer.load_checkpoint(bp.WEIGHTS))
    net = infer.LearnedOptimizer(**data["config"]["network"]).cuda().eval()
    net.load_state_dict(data["network"])
    with (bp.RESULTS / "residual.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cell_mm", "young_pa", "iterations", "relative_imbalance"])
        for level in [1, 2, 4]:
            for young in [1e6, 1e9]:
                for it in [15, 240, 960]:
                    sweep.idle_check()
                    writer.writerow([25 / level, young, it, ratio(level, young, it, net)])


if __name__ == "__main__":
    main()
