"""Check native shared state. Example: shared.py OUT -> OUT/shared.csv."""

import argparse
import csv
from pathlib import Path

import newton
from newton.solvers import SolverMuJoCo
from newton_neural.nedo import SolverNeDO
import numpy as np
import torch

from drop import DT, MASS, START, STEPS, pad
from feedback import inferred_force


def simulate(forces=None):
    """Use shared buffers. Example: forces=None -> unmodified force inputs."""
    model = pad(shared=True)
    mass = float(model.body_mass.numpy()[0])
    np.testing.assert_allclose(mass, MASS, rtol=1e-5)
    rigid = SolverMuJoCo(model, use_mujoco_cpu=True, integrator="euler")
    soft = SolverNeDO(model, iterations=20, integrate_with_external_rigid_solver=True,
                      collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=.002),
                      compile=False, precision="fp32")
    obs = soft.observables([SolverNeDO.ObservableKind.CONTACT_F])
    old, new, control = model.state(), model.state(), model.control()
    rows = []
    for i in range(STEPS):
        # The control applies a prescribed recorded load only, with no live feedback.
        if forces is not None:
            load = np.zeros((1, 6), dtype=np.float32)
            load[0, 2] = forces[i]
            old.body_f.assign(load)
        before = float(old.body_qd.numpy()[0, 2])
        applied = float(old.body_f.numpy()[0, 2])
        rigid.step(old, new, control, None, DT)
        soft.step(old, new, control, None, DT, observables=obs)
        rows.append(sample(i, soft, obs, old, new, before, applied, mass))
        old, new = new, old
    return rows


def sample(index, soft, obs, old, new, before, applied, mass):
    """Read actual contact rows. Example: first accepted step -> step 1 record."""
    # Capture both possible destinations before swapping state references.
    c = soft.contacts
    count = int(c.soft_contact_count.numpy()[0])
    if count > c.soft_contact_max:
        raise OverflowError("Dropped contact candidates")
    start = c.rigid_contact_max
    force = float(obs.contact_f.numpy()[start:start + count, 2].sum())
    after = float(new.body_qd.numpy()[0, 2])
    return dict(step=index + 1, applied_n=applied, export_n=force,
                old_buffer_n=float(old.body_f.numpy()[0, 2]),
                new_buffer_n=float(new.body_f.numpy()[0, 2]),
                z_m=float(new.body_q.numpy()[0, 2]), vz_m_s=after,
                inferred_n=inferred_force(mass, before, after, DT))


def main():
    """Compare feedback and replay. Example: shared.py OUT -> two CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    torch.manual_seed(0)
    primary = simulate()
    # Replay only the first nonzero measured force for one step.
    forces = [0.] * STEPS
    first = next(i for i, row in enumerate(primary) if row["export_n"] > 0.)
    forces[first + 1] = primary[first]["export_n"]
    replay = simulate(forces)
    for name, rows in (("shared", primary), ("pulse", replay)):
        with (out / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(name, rows[first + 1], rows[-1], START - rows[-1]["z_m"])


if __name__ == "__main__":
    main()
