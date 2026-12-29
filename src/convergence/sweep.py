"""Run a short GPU batch. Example: sweep.py 1,1e6,1,15,120,12 -> one JSON."""

import argparse
import json
import os
import sys
import time

import numpy as np
import pynvml
import torch
import yaml

import beam_probe as bp
import infer


def idle_check() -> None:
    """Reject competing work. Example: second compute PID -> RuntimeError."""
    # A stable 34 MiB MPS daemon is the only allowed idle service.
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != pynvml.nvmlDeviceGetUUID(gpu):
        raise RuntimeError("Expected only GPU 0")
    for job in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
        if job.pid == os.getpid():
            continue
        if job.usedGpuMemory != 35717120 or pynvml.nvmlSystemGetProcessName(job.pid) != "nvidia-cuda-mps-server":
            raise RuntimeError("Competing workload")


def setup(plan: dict, network):
    """Build the pinned beam. Example: level 1 -> 153 vertices."""
    # Generate the same scene and tetrahedra as infer.py.
    cfg = infer.load_config(bp.NEDO / "config.yaml")
    physics = infer.replace(cfg.physics, **plan["physics"])
    solver_config = infer.replace(cfg.solver, **plan["solver"])
    scene = infer.generated_scene(plan, bp.NEDO, physics.dt, torch.device("cuda"))
    model = infer.TetModelBuilder(
        scene.rest, scene.tets, pinned=scene.pin_mask,
        tet_stiffness_scale=scene.tet_stiffness_scale,
    ).build(infer.TetMaterial(**plan["material"]), physics,
            filter_rings=solver_config.filter_rings)
    solver = infer.Solver(model, network, scene.body_faces, config=solver_config,
                          prescribe_pins=scene.prescribe_before_step)
    control = infer.Control(scene.body_at(0), scene.body_at(0), scene.pins_at(0))
    return solver, control, infer.State(scene.positions.clone(), scene.velocity.clone())


def read_state(model, state, center: int) -> list:
    """Measure orientation and tip. Example: at rest -> step 0, 0 mm, J=1."""
    # Use the signed triple product to avoid small matrix decompositions.
    p = state.positions[model.tets]
    a, b, c = (p[:, 1:] - p[:, :1]).unbind(1)
    ratio = (a * torch.linalg.cross(b, c)).sum(1) / (6 * model.tet_volume)
    tip = (model.rest[center, 1] - state.positions[center, 1]) * 1000
    row = torch.stack([tip, ratio.min(), ratio.max(), state.velocity.abs().max()])
    return [state.frame] + row.tolist()


def run(case: str, network) -> None:
    """Measure sampled trajectories. Example: 1,1e5,1,10,120,12 -> 12 steps."""
    level, young, contrast, it, hz, steps = map(float, case.split(",")[:6])
    args = argparse.Namespace(level=int(level), young=young, contrast=contrast,
                              iterations=int(it), hz=int(hz))
    plan = bp.configuration(args)
    plan["steps"] = int(steps)
    solver, control, state = setup(plan, network)
    model = solver.model
    target = model.rest.new_tensor([0.4, 0.025, 0.025])
    center = int((model.rest - target).norm(dim=1).argmin())
    rows = []
    status = "complete"
    start = time.monotonic()
    # Monitor every step for stress probes, otherwise sample every four.
    stride = 1 if steps <= 48 or ",dense" in case else 4
    while state.frame < steps:
        size = min(stride, int(steps) - state.frame)
        solver.step_many(state, [control] * size, compute_last_energy=False)
        row = read_state(model, state, center)
        if not np.isfinite(row).all():
            status = "nonfinite"
            break
        rows.append(row)
        if row[2] <= 0:
            status = "inverted"
            break
    data = dict(case=case, plan=plan, vertices=len(model.rest), tets=len(model.tets),
                status=status, stride=stride, last_step=state.frame, seconds=time.monotonic() - start,
                columns=["step", "down_mm", "min_J", "max_J", "max_speed_component"],
                samples=rows)
    path = bp.RESULTS / (case.replace(",", "_") + ".json")
    if level == 1 and contrast == 100:
        np.save(path.with_suffix(".npy"), state.positions.cpu().numpy())
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    print(case, status, state.frame, rows[-1] if rows else None, flush=True)


@torch.no_grad()
def main() -> None:
    """Execute the requested batch. Example: two case strings -> two files."""
    # Load the released weights once, with fresh solver state per case.
    idle_check()
    bp.RESULTS.mkdir(exist_ok=True, parents=True)
    data = infer.inference_weights(infer.load_checkpoint(bp.WEIGHTS))
    network = infer.LearnedOptimizer(**data["config"]["network"]).cuda().eval()
    network.load_state_dict(data["network"])
    for case in sys.argv[1:]:
        idle_check()
        run(case, network)
        idle_check()


if __name__ == "__main__":
    main()
