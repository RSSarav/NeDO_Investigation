"""Solve the uniform cantilever in float64. Example: reference.py 1,1e6,120,12."""

import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

RESULTS = Path(__file__).resolve().parents[2] / "experiments/convergence/results"


def mesh(r: int):
    """Construct a nested Cartesian grid. Example: r=1 -> 384 tetrahedra."""
    size = np.array([16, 2, 2]) * r
    strides = np.array([(size[1]+1)**2, size[2]+1, 1])
    xyz = np.indices(size + 1).reshape(3, -1).T * (0.025 / r)
    starts = np.indices(size).reshape(3, -1).T @ strides
    # Each path through a cube follows one permutation of its three axes.
    cells = [starts[:, None] + np.r_[0, np.cumsum(order)]
             for order in itertools.permutations(strides)]
    return xyz, np.concatenate(cells)


def geometry(x, cells, dt):
    """Assemble basis gradients and lumped inertia. Example: 1 L -> 1 kg."""
    # Reference orientation cancels in the deformation gradient.
    dm = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    volume = abs(np.linalg.det(dm[0])) / 6
    inv = np.linalg.inv(dm)
    shape = np.concatenate([-inv.sum(1, keepdims=True), inv], axis=1)
    mass = np.bincount(cells.ravel()) * volume * 1000 / 4
    np.testing.assert_allclose(mass.sum(), 1.0)
    return shape, volume, mass[:, None] / dt**2


def forces(x, cells, shape, volume, mu, lam):
    """Evaluate neo-Hookean nodal gradients. Example: undeformed -> near zero."""
    # Apply the stable energy with unshifted lambda used in the beam YAML.
    f = x[cells].transpose(0, 2, 1) @ shape
    j = np.linalg.det(f)
    if j.min() <= 0:
        raise FloatingPointError("Inverted reference trial")
    c = j[:, None, None] * (shape @ np.linalg.inv(f))
    pressure = (lam * (j - 1) - mu)[:, None, None]
    local = volume[:, None, None] * (mu * (shape @ f.transpose(0, 2, 1)) + pressure * c)
    gradient = np.zeros_like(x)
    np.add.at(gradient, cells.ravel(), local.reshape(-1, 3))
    return gradient, c, pressure[:, 0, 0] / j


def tangent(cells, shape, volume, mu, lam, inertia, free, c, pressure):
    """Factor the constrained Hessian. Example: level 1 -> 432 free DOFs."""
    # Differentiate the cofactor stress analytically in each 3 x 3 block.
    dot = (shape @ shape.transpose(0, 2, 1))[:, :, :, None, None]
    outer = np.einsum("tai,tbj->tabij", c, c)
    blocks = mu * dot * np.eye(3) + lam * outer
    blocks += pressure[:, None, None, None, None] * (outer - outer.swapaxes(1, 2))
    values = volume[:, None, None] * blocks.transpose(0, 1, 3, 2, 4).reshape(-1, 12, 12)
    dofs = (cells[..., None] * 3 + np.arange(3)).reshape(-1, 12)
    i = np.broadcast_to(dofs[:, :, None], values.shape).ravel()
    k = np.broadcast_to(dofs[:, None, :], values.shape).ravel()
    matrix = sparse.coo_matrix((values.ravel(), (i, k))).tocsc()
    matrix += sparse.diags(np.repeat(inertia.ravel(), 3))
    keep = free.repeat(3)
    return factorized(matrix[keep][:, keep].tocsc())


def solve(spec: str) -> None:
    """Integrate implicit Euler. Example: 1,1e6,120,12 -> 100 ms trajectory."""
    r, young, hz, steps = map(float, spec.split(",")[:4])
    dt = 1 / hz
    x, cells = mesh(int(r))
    shape, volume, inertia = geometry(x, cells, dt)
    contrast = float(spec.split(",")[4]) if len(spec.split(",")) > 4 else 1.0
    band = (x[cells, 0].mean(1) / 0.05).astype(int) % 2
    volume = volume * np.where(band == 1, contrast, 1.0)
    free = x[:, 0] > 0
    center = np.linalg.norm(x - [0.4, 0.025, 0.025], axis=1).argmin()
    mu, lam = young / 2.6, young * 0.3 / (1.3 * 0.4)
    v = np.zeros_like(x)
    linear = None
    rows = []
    # Refresh the exact tangent periodically and iterate to force balance.
    for step in range(1, int(steps) + 1):
        y = x + dt * np.exp(-8 * dt) * v
        y[:, 1] -= 9.81 * dt**2
        z = x.copy()
        for k in range(50):
            grad, c, p = forces(z, cells, shape, volume, mu, lam)
            residual = (grad + inertia * (z - y))[free].ravel()
            norm = np.linalg.norm(residual)
            if norm < 1e-7:
                break
            if linear is None or contrast > 100 or (k and k % 8 == 0):
                linear = tangent(cells, shape, volume, mu, lam, inertia, free, c, p)
            z[free] -= linear(residual).reshape(-1, 3)
        else:
            raise RuntimeError(f"Unresolved step {step}, residual {norm}")
        v, x = (z - x) / dt, z
        rows.append([step, float(1000 * (0.025 - x[center, 1])), float(norm), k])
    path = RESULTS / ("ref_" + spec.replace(",", "_") + ".json")
    path.write_text(json.dumps(dict(case=spec, samples=rows)))
    if contrast != 1:
        np.save(path.with_suffix(".npy"), x)
    print(spec, rows[-1], flush=True)


if __name__ == "__main__":
    for case in sys.argv[1:]:
        solve(case)
