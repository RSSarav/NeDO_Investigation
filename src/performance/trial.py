"""Measure one standalone scene. Example: trial.py sphere OUT -> OUT/windows.jsonl."""

import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import infer


def digest(path: Path) -> str:
    """Hash one input. Example: empty file -> SHA-256 beginning e3b0c442."""
    # Stream large scene files.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_model(scene, config, plan):
    """Build the released model. Example: ball scene -> tetrahedral model."""
    # Preserve the material convention and per-element attributes.
    if scene.tets is not None:
        builder = infer.TetModelBuilder(
            scene.rest, scene.tets, pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale)
        material = infer.TetMaterial(**plan["material"])
    else:
        builder = infer.ModelBuilder(
            scene.rest, scene.faces, pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios))
        material = config.material
    return builder.build(material, config.physics,
                         filter_rings=config.solver.filter_rings)


def prepare(name: str, out: Path):
    """Load inputs and record provenance. Example: sphere, OUT -> solver inputs."""
    root = Path(infer.__file__).resolve().parent
    weights = root / "checkpoints/2026-12-05.pt"
    path = root / "examples/configs" / f"{name}.yaml"
    plan, config, scene = infer.load_plan_and_scene(path, infer.resolve_device())
    if any(plan.get(k) for k in ("deformable_body", "body_motion",
                                  "exclude_hand_contact", "attachment_stiffness")):
        raise ValueError("Unsupported scene variant")
    # Match the released checkpoint and mesh ordering.
    data = infer.inference_weights(infer.load_checkpoint(weights))
    network = infer.LearnedOptimizer(**data["config"]["network"]).cuda().eval()
    network.load_state_dict(data["network"])
    _, inverse = infer.reorder_scene(scene)
    model = build_model(scene, config, plan)
    solver = infer.Solver(model, network, scene.body_faces, config=config.solver,
                          prescribe_pins=scene.prescribe_before_step)
    solver.energy = infer.with_scene_constraints(solver.energy, scene, plan)
    inputs = [path, root / "config.yaml", weights]
    if "sequence" in plan:
        asset = (path.parent / plan["sequence"]).resolve()
        inputs.extend(asset.rglob("*") if asset.is_dir() else [asset])
    manifest = dict(plan=plan, config=dataclasses.asdict(config),
                    vertices=len(scene.rest), dtype=str(scene.positions.dtype),
                    triangles=len(model.faces), body_faces=len(scene.body_faces),
                    tets=0 if scene.tets is None else len(scene.tets),
                    hashes={str(p): digest(p) for p in inputs if p.is_file()})
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2))
    return scene, solver, config.physics.dt, inverse


def advance(scene, solver, state, body, dt: float):
    """Advance three native batches. Example: state at 60 -> state at 90."""
    # Include time-varying controls in the measured work.
    for _ in range(3):
        controls = []
        for frame in range(state.frame + 1, state.frame + 11):
            current = scene.body_at(frame * dt)
            pins = scene.pins_at(frame * dt).cuda() if solver.has_pins else None
            controls.append(infer.Control(body, current, pins, None))
            body = current
        solver.step_many(state, controls, compute_last_energy=False)
    return body


def check_state(state, solver) -> None:
    """Reject invalid samples. Example: NaN velocity -> FloatingPointError."""
    # Check the latest detector buffers as in upstream compute_metrics.
    for tensor in (state.positions, state.velocity):
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Nonfinite state at {state.frame}")
    detector = solver.detector
    for kind in ("vt", "ee"):
        limit = getattr(detector.config, kind + "_buffer_size")
        if limit is not None and kind in detector.buffers:
            if int(detector.buffers[kind][1].max()) > limit:
                raise RuntimeError(f"Dropped {kind} candidates at {state.frame}")


def measure(scene, solver, dt: float, inverse, out: Path) -> None:
    """Record window costs. Example: 1,200 steps -> 2 warm and 38 timed rows."""
    state = infer.State(scene.positions.clone(), scene.velocity.clone())
    body = scene.body_at(0)
    steps = int(np.floor((scene.times[-1] - scene.times[0]) / dt + 1e-7))
    if steps <= 60 or steps % 30:
        raise ValueError(f"Unexpected duration {steps}")
    samples = {}
    with (out / "windows.jsonl").open("x") as stream:
        for start in range(0, steps, 30):
            graph = solver.iteration_graph
            # Wait only at window boundaries. Keep validation outside.
            torch.cuda.synchronize()
            begin = time.monotonic_ns()
            body = advance(scene, solver, state, body, dt)
            torch.cuda.synchronize()
            end = time.monotonic_ns()
            if state.frame != start + 30 or solver.iteration_graph is None:
                raise RuntimeError(f"Invalid progress at {state.frame}")
            check_state(state, solver)
            row = dict(step=state.frame, start_ns=begin, end_ns=end,
                       warmup=start < 60, ms_step=(end - begin) / 30e6,
                       graph_changed=graph is not solver.iteration_graph,
                       speed_max=float(state.velocity.abs().max()))
            print(json.dumps(row), file=stream, flush=True)
            if state.frame in (60, 120, steps):
                # Restore original vertex order for comparison with infer.py.
                xyz = state.positions.cpu().numpy().copy()
                samples[str(state.frame)] = xyz if inverse is None else xyz[inverse.cpu().numpy()]
    np.savez(out / "samples.npz", **samples)


@torch.no_grad()
def run(name: str, out: Path) -> None:
    """Run one fresh worker. Example: franka, OUT -> OUT/device.json."""
    # Create the CUDA context before loading the weights.
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.init()
    torch.cuda.synchronize()
    device = torch.cuda.get_device_properties(0)
    (out / "ready").touch()
    deadline = time.monotonic() + 30
    while not (out / "sampled").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Missing NVML baseline")
        time.sleep(0.01)
    inputs = prepare(name, out)
    torch.cuda.synchronize()
    loaded = time.monotonic_ns()
    measure(*inputs, out)
    info = dict(gpu=device.name, torch=torch.__version__, cuda=torch.version.cuda,
                loaded_ns=loaded, seed=0, dt=inputs[2],
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())
    (out / "device.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
