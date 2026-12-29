"""Record a direct MuJoCo / NeDO handoff test.

Example:
    python drop.py OUT writes OUT/steps.csv and OUT/geometry.npz.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import newton
from newton_neural.nedo import SolverNeDO
import numpy as np
import torch
import warp as wp

from feedback import inferred_force

DT = 1 / 600
MASS = 0.1
G = 9.81
START = 0.017
STEPS = 15


def slider():
    """Build the single-axis rigid control. Example: slider() -> model and state."""
    # The pad exists only in NeDO. MuJoCo owns the slider's vertical motion.
    xml = f"""<mujoco><option timestep="{DT}" gravity="0 0 -{G}"/>
    <worldbody><body pos="0 0 {START}">
    <joint type="slide" axis="0 0 1"/>
    <geom type="box" size=".01 .01 .005" mass="{MASS}"/>
    </body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    return model, mj.MjData(model)


def pad(shared=False):
    """Make the proxy and fixed-base pad. Example: pad() -> 2646 nodes."""
    b = newton.ModelBuilder()
    pose = wp.transform(wp.vec3(0., 0., START), wp.quat_identity())
    if shared:
        # A 20 x 20 x 10 mm box weighs 100 g at 25,000 kg/m³.
        body = b.add_link(xform=pose)
        joint = b.add_joint_prismatic(-1, body, parent_xform=pose, axis=wp.vec3(0., 0., 1.),
                                      damping=0., armature=0.)
        b.add_articulation([joint])
    else:
        body = b.add_body(xform=pose)
    cfg = b.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = 1000., 0., 0., 0.
    if shared:
        cfg.density = 25000.
    b.add_shape_box(body, hx=.01, hy=.01, hz=.005, cfg=cfg)
    # Rotate the grid so its fixed local y=0 layer lies on world z=0.
    b.add_soft_grid(pos=wp.vec3(-.02, .02, 0.), vel=wp.vec3(0.),
                    rot=wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), np.pi / 2),
                    dim_x=20, dim_y=5, dim_z=20, fix_bottom=True,
                    cell_x=.002, cell_y=.002, cell_z=.002, density=1000.,
                    k_mu=37037.037, k_lambda=86419.753, k_damp=0.,
                    particle_radius=.001)
    b.color()
    model = b.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1000., 0., 0.
    return model


def soft_step(solver, old, new, control, obs, data):
    """Present the MuJoCo pose. Example: precontact step -> 0 N reaction."""
    # Copy motion only, leaving both force buffers observable.
    pose, velocity = new.body_q.numpy(), new.body_qd.numpy()
    pose[0, 2], velocity[0, 2] = START + data.qpos[0], data.qvel[0]
    new.body_q.assign(pose)
    new.body_qd.assign(velocity)
    solver.step(old, new, control, None, DT, observables=obs)
    contacts = solver.contacts
    count = int(contacts.soft_contact_count.numpy()[0])
    if count > contacts.soft_contact_max:
        raise OverflowError("Truncated contact rows")
    # The only shape belongs to the slider. Soft rows follow rigid capacity.
    offset = contacts.rigid_contact_max
    rows = obs.contact_f.numpy()[offset:offset + count]
    return count, float(rows[:, 2].sum()), float(new.body_f.numpy()[0, 2])


def advance(pair):
    """Measure one rigid step. Example: free fall -> inferred 0 N."""
    model, data = pair
    # Record the independent acceleration measurement before the next exchange.
    before = float(data.qvel[0])
    mj.mj_step(model, data)
    return inferred_force(MASS, before, float(data.qvel[0]), DT)


def record():
    """Capture three trajectories. Example: record() -> rows and mesh frames."""
    torch.manual_seed(0)
    model = pad()
    solver = SolverNeDO(model, iterations=20, integrate_with_external_rigid_solver=True,
                        collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=.002),
                        compile=False, precision="fp32")
    obs = solver.observables([SolverNeDO.ObservableKind.CONTACT_F])
    old, new, control = model.state(), model.state(), model.control()
    free, held, active = slider(), slider(), slider()
    held[1].xfrc_applied[1, 2] = MASS * G
    rows, frames = [], [old.particle_q.numpy().copy()]
    for step in range(1, STEPS + 1):
        # Compare against both independent MuJoCo controls at the same instant.
        f_free, f_held, f_active = map(advance, (free, held, active))
        data = active[1]
        count, force, buffer = soft_step(solver, old, new, control, obs, data)
        frames.append(new.particle_q.numpy().copy())
        rows.append(dict(step=step, time_s=step * DT, free_z_m=START + free[1].qpos[0],
                         held_z_m=START + held[1].qpos[0], z_m=START + data.qpos[0],
                         vz_m_s=data.qvel[0], soft_rows=count, export_n=force,
                         proxy_buffer_n=buffer, applied_n=data.xfrc_applied[1, 2],
                         inferred_n=f_active, free_inferred_n=f_free, held_inferred_n=f_held))
        old, new = new, old
    return rows, np.stack(frames)


def main():
    """Save measured traces. Example: drop.py OUT -> OUT/summary.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows, frames = record()
    if not np.isfinite(frames).all():
        raise ValueError("Nonfinite pad coordinates")
    with (out / "steps.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "geometry.npz", xyz=frames)
    # Verify control behavior and identify any one-way response.
    stats = dict(peak_export_n=max(r["export_n"] for r in rows),
                 max_diff_m=max(abs(r["z_m"] - r["free_z_m"]) for r in rows),
                 max_held_drift_m=max(abs(r["held_z_m"] - START) for r in rows),
                 peak_inferred_n=max(abs(r["inferred_n"]) for r in rows),
                 final_drop_mm=1000 * (START - rows[-1]["z_m"]),
                 nodes=frames.shape[1], mujoco=mj.__version__, newton=newton.__version__)
    print(stats)
    (out / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
