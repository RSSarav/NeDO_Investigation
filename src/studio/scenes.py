"""Prepare measured geometry. Example: fold(stage) sets up the paired sheet view."""

from pathlib import Path

import numpy as np
import trimesh

from stage import mi

ROOT = Path(__file__).resolve().parents[2] / "experiments"
STOCK = ROOT / "performance/results/smoke.qYvShxvA"
DROP = ROOT / "coupling/results/drop"
PAPER = ROOT / "plasticity/results"
STEEL = [0.30, 0.35, 0.41]
INK = [0.035, 0.052, 0.082]
IVORY = [0.77, 0.78, 0.79]
BLUE = [0.028, 0.26, 0.53]
GOLD = [0.83, 0.285, 0.044]


def box(stage, center, size, color, bevel=0.0, metal=0.0):
    """Make a chamfered block. Example: size [1,1,1] gives a unit cube."""
    # Round the edges inward, retaining the measured external dimensions.
    if bevel:
        ball = trimesh.creation.icosphere(subdivisions=2, radius=bevel).vertices
        corners = trimesh.creation.box(
            extents=np.asarray(size) - 2 * bevel
        ).vertices
        block = trimesh.convex.convex_hull(
            (corners[:, None] + ball).reshape(-1, 3)
        )
    else:
        block = trimesh.creation.box(extents=size)
    points = block.vertices + np.asarray(center)[..., None, :]
    stage.add(points, block.faces, color, 0.30, metal, smooth=False)


def pieces(stage, xyz, faces, labels, palette, smooth=True):
    """Split by material. Example: five cloth IDs -> five distinct layers."""
    for key, color in enumerate(palette):
        # Remove unused points without changing a triangle's position.
        selected = faces[labels == key]
        if selected.size:
            ids, local = np.unique(selected.ravel(), return_inverse=True)
            stage.add(
                xyz[..., ids, :], local.reshape(-1, 3), color, smooth=smooth
            )


def shirt(stage):
    """Load folding motion. Example: frame 1014 -> final shirt."""
    data = np.load(STOCK / "franka/rollout.npz")
    stage.camera([-0.06, 0.32, 0.51], [0.60, 1.06, 1.37], 1.36, 0.0)
    stage.add(data["positions"], data["faces"], BLUE, 0.75)
    v, f = data["body_positions"], data["body_faces"]
    # Keep the released robot meshes and give the joints a darker finish.
    groups = np.searchsorted(
        [102, 254, 406, 558, 710, 862, 964, 1066, 1168], f[:, 0], side="right"
    )
    mask = f[:, 0] < 1232
    pieces(
        stage,
        v,
        f[mask],
        groups[mask],
        [STEEL, IVORY, INK, IVORY, IVORY, INK, IVORY, STEEL, IVORY, INK],
    )
    box(stage, [0, 0.1, 0.5], [0.8, 0.2, 0.8], INK, 0.008, 0.22)


def sheets(stage):
    """Load layered fabric. Example: frame 60 -> end of settling."""
    data = np.load(STOCK / "sphere/rollout.npz")
    stage.camera([0, 0.30, 0], [0.45, 0.58, 1.0], 1.35, 0.0)
    faces = data["faces"]
    pieces(
        stage,
        data["positions"],
        faces,
        data["component_id"][faces[:, 0]],
        [
            BLUE,
            [0.06, 0.51, 0.43],
            [0.96, 0.58, 0.07],
            [0.55, 0.13, 0.045],
            [0.78, 0.105, 0.18],
        ],
    )
    # The last vertices are the ground, already represented by the studio floor.
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
    stage.add(mesh.vertices + [0, 0.2, 0], mesh.faces, STEEL, 0.24, 0.64)


def ball(stage, detail=False):
    """Load the tetrahedral ball surface. Example: frame 10 -> impact."""
    data = np.load(STOCK / "squishy-ball/rollout.npz")
    if detail:
        stage.camera([0, 0.16, 0], [-0.37, 0.30, 1], 0.59, 0.0)
    else:
        stage.camera([0, 0.385, 0], [0.25, 0.29, 1.0], 1.18, 0.0)
    stage.add(data["positions"], data["faces"], [0.86, 0.085, 0.19], 0.29)


def grid_faces(n, m):
    """Triangulate an ordered grid. Example: 2 by 2 -> two triangles."""
    # Use one diagonal consistently across adjacent cells.
    a = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return np.vstack(
        [np.stack([a, a + 1, a + m], 1), np.stack([a + 1, a + m + 1, a + m], 1)]
    )


def contact(stage):
    """Replay the free slider. Example: frame 15 -> 3.27 mm descent."""
    stage.camera([0, 0.010, 0], [0.51, 0.33, 1], 0.054, -0.003)
    pos = np.load(DROP / "geometry.npz")["xyz"]
    grid = pos.reshape(16, 21, 6, 21, 3)[..., [0, 2, 1]]
    # Show the measured pad surface at node centers, as in the trace replay.
    for part in (
        grid[:, :, -1],
        grid[:, :, 0],
        grid[:, 0],
        grid[:, -1],
        grid[:, :, :, 0],
        grid[:, :, :, -1],
    ):
        stage.add(
            part.reshape(16, -1, 3),
            grid_faces(*part.shape[1:3]),
            [0.018, 0.41, 0.33],
            0.38,
        )
    data = np.genfromtxt(DROP / "steps.csv", delimiter=",", names=True)
    cent = np.zeros((16, 3))
    cent[:, 1] = np.r_[0.017, data["z_m"]]
    box(stage, cent, [0.02, 0.01, 0.02], [0.25, 0.31, 0.39], 0.00045, 0.74)
    box(stage, [0, -0.0015, 0], [0.046, 0.003, 0.046], INK, 0.0005, 0.5)
    return data


def paper_texture(color):
    """Make matte stationery. Example: warm stock -> subtle crosswise ruling."""
    # The ruling stays attached to the rest geometry as the sheet bends.
    rng = np.random.default_rng(19)
    values = rng.normal(1.0, 0.064, (512, 1280, 1)) * color
    values[:, 48::80] *= 0.35
    values[:, 49::80] *= 0.65
    values[66:69] *= [0.95, 0.53, 0.47]
    return dict(type="bitmap", bitmap=mi.Bitmap(values.astype("f")), raw=True)


def fold(stage, detail=False):
    """Show the native strip and separate yielding model. Example: index 75 -> release."""
    if detail:
        stage.camera(
            [-0.017, 0.022, 0],
            [-0.12, 0.23, 1],
            0.095,
            -0.00045,
            [0.060, 0.075, 0.091],
        )
    else:
        stage.camera(
            [0, 0.018, 0],
            [-0.64, 0.62, 1],
            0.146,
            -0.00045,
            [0.060, 0.075, 0.091],
        )
    mesh = np.load(PAPER / "strip.lm5wh75k/mesh_20_600_60_135.npz")
    curve = np.loadtxt(
        PAPER / "release.k6m3k3z8/eq16_135_300_0.25.csv",
        delimiter=",",
        skiprows=1,
    )
    angles = np.interp(np.arange(316) / 60, curve[:, 0], curve[:, 1])
    x, z = np.meshgrid(
        np.linspace(-0.05, 0.05, 21), np.linspace(0.02, -0.02, 9), indexing="ij"
    )
    rad = np.radians(angles[:, None, None])
    poses = np.stack(
        [
            x.clip(max=0) + x.clip(min=0) * np.cos(rad),
            x.clip(min=0) * np.sin(rad),
            np.broadcast_to(z, (316, 21, 9)),
        ],
        -1,
    )
    native = poses.copy()
    native[75:] = mesh["xyz"].reshape(241, 21, 9, 3)[..., [0, 2, 1]] * [
        1,
        1,
        -1,
    ]
    uv = np.stack([x * 9.96 + 0.5, z * 24.9 + 0.5], -1)
    # Split at the actual hinge so lighting cannot round off the crease.
    spacing = 0.036 if detail else 0.058
    for xyz, offset, color in [
        (native, -spacing, [0.21, 0.55, 0.79]),
        (poses, spacing, [0.95, 0.55, 0.185]),
    ]:
        for start in (0, 10):
            depth = 0.12 if detail else 0.64
            section = xyz[:, start : start + 11].reshape(316, -1, 3) + [
                offset,
                0,
                depth * offset,
            ]
            stage.add(
                section,
                grid_faces(11, 9),
                paper_texture(color),
                0.79,
                uv=uv[start : start + 11].reshape(-1, 2),
            )
    return np.stack([np.r_[angles[:75], mesh["tip"]], angles], 1)


def beam(stage):
    """Compare true solver histories. Example: frame 120 -> one simulated second."""
    stage.camera([0.165, -0.18, 0.025], [0.11, 0.25, 1], 0.89, -0.49)
    results = []
    for k, dx in [(15, -0.32), (400, 0.32)]:
        data = np.load(ROOT / f"convergence/results/studio/beam{k}/rollout.npz")
        v, faces = data["positions"], data["faces"]
        # Color elements by the two material bands in the supplied configuration.
        band = (v[0, faces, 0].mean(1) / 0.05).astype(int) % 2
        pieces(stage, v + [dx, 0, 0], faces, band, [BLUE, GOLD], False)
        box(
            stage,
            [dx - 0.036, 0.025, 0.025],
            [0.072, 0.098, 0.098],
            STEEL,
            0.006,
            0.7,
        )
        box(
            stage,
            [dx - 0.061, -0.231, 0.025],
            [0.04, 0.518, 0.06],
            INK,
            0.004,
            0.45,
        )
        box(
            stage,
            [dx - 0.061, -0.478, 0.025],
            [0.17, 0.024, 0.19],
            STEEL,
            0.006,
            0.63,
        )
        node = np.linalg.norm(v[0] - [0.4, 0.025, 0.025], axis=1).argmin()
        results.append((0.025 - v[:, node, 1]) * 1000)
    return np.stack(results, 1)
