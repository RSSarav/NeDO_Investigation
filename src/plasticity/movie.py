"""Render measured deformation. Example: movie.py -> fold.mp4 and preview.png."""

from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2] / "experiments/plasticity/results"
INK, BLUE, RED = "#182D40", "#11677D", "#B84B28"


@lru_cache
def font(size: int, bold: bool):
    """Cache the label face. Example: 20, True -> 20 px bold."""
    # Use the system font with a degree glyph.
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf", size)


def label(draw, x: int, y: int, value: str, size: int, color=INK, bold=False):
    """Draw centered text. Example: 80, 60, A -> A centered on (80, 60)."""
    # Anchor numeric labels consistently during motion.
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor="mm")


def hinged(degrees: float) -> np.ndarray:
    """Reconstruct the control geometry. Example: 0 degrees -> horizontal sheet."""
    # The two rigid panels have exactly one rotational degree of freedom.
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 21), np.linspace(-0.02, 0.02, 9),
                       indexing="ij")
    theta = np.radians(degrees)
    return np.stack((np.minimum(x, 0) + np.maximum(x, 0) * np.cos(theta),
                     y, np.maximum(x, 0) * np.sin(theta)), axis=-1)


def sheet(draw, xyz, cx: int, accent: str):
    """Project a simulated sheet. Example: flat mesh -> two joined rectangles."""
    x, y, z = xyz.transpose(2, 0, 1)
    # Orthographic camera with a fixed elevation and azimuth.
    u = 0.94 * x + 0.34 * y
    v = 0.34 * x - 0.94 * y
    points = np.stack((cx + 4720 * u, 432 + 4720 * (0.37 * v - 0.93 * z)), axis=-1)
    depth = 0.93 * v + 0.37 * z
    cells = []
    for i in range(20):
        for j in range(8):
            patch = points[i:i + 2, j:j + 2]
            polygon = [tuple(patch[k, l]) for k, l in ((0, 0), (0, 1), (1, 1), (1, 0))]
            cells.append((depth[i:i + 2, j:j + 2].sum(), i, polygon))
    for _, i, polygon in sorted(cells):
        # Show the fixed half in slate and highlight the free half.
        fill = "#C7D2D8" if i < 10 else ("#84CDDB" if accent == BLUE else "#FFC599")
        draw.polygon(polygon, fill=fill, outline="#8098A5" if i < 10 else accent)
    draw.line(list(map(tuple, points[10])), fill=INK, width=3)


def frame(time_s, mesh, angles, plastic):
    """Draw one replay sample. Example: 1.25 s -> release boundary."""
    image = Image.new("RGB", (1280, 720), "#F5F4F0")
    draw = ImageDraw.Draw(image)
    label(draw, 640, 37, "Does the fold stay after release?", 36, bold=True)
    draw.line((640, 91, 640, 563), fill="#C5CDD0", width=2)
    step = round((time_s - 1.25) * 60)
    control = plastic[min(round(time_s * 300), len(plastic) - 1)]
    # The release solver starts at the fully prescribed crease.
    left = hinged(control) if step < 0 else mesh[step]
    angle = control if step < 0 else angles[step]
    for cx, title, detail, color, geometry, value in (
        (320, "Standalone NeDO", "Flexible sheet  /  elastic material", BLUE, left, angle),
        (960, "Separate plastic control", "Two rigid panels  /  Equation 16", RED, hinged(control), control)
    ):
        label(draw, cx, 106, title, 28, color, True)
        label(draw, cx, 141, detail, 20)
        sheet(draw, geometry, cx, color)
        label(draw, cx, 540, f"Tip angle   {value:.1f}°", 27, color, True)
    if time_s >= 3.25:
        label(draw, 320, 572, "Still moving  ·  no plastic state", 17, BLUE, True)
        label(draw, 960, 572, "Settled pose  ·  changed rest angle", 17, RED, True)
    phase = "Prescribed fold" if time_s < 1 else "Hold" if step < 0 else "Free release"
    label(draw, 640, 602, f"{phase}     /     {time_s:.2f} s", 25, bold=True)
    draw.line((80, 642, 1200, 642), fill="#CCD4DB", width=6)
    draw.line((80, 642, 80 + 1120 * time_s / 5.25, 642), fill=INK, width=6)
    draw.line((347, 630, 347, 654), fill=RED, width=3)
    label(draw, 640, 685, "Gray half fixed   •   Flat = 0°   •   Half-speed replay", 19)
    return image


def main() -> None:
    """Encode the release. Example: two traces -> 316 frames at 30 fps."""
    mesh_file, = ROOT.glob("strip.*/mesh_20_600_60_135.npz")
    trace_file, = ROOT.glob("release.*/eq16_135_300_0.25.csv")
    mesh = np.load(mesh_file)
    xyz = mesh["xyz"].reshape(241, 21, 9, 3)
    plastic = np.loadtxt(trace_file, delimiter=",", skiprows=1)[:, 1]
    # Extend only the fully settled control pose for the final two seconds.
    writer = ffmpeg.write_frames(str(ROOT / "fold.mp4"), (1280, 720), fps=30,
                                 codec="libx264", quality=8, output_params=["-threads", "2"])
    writer.send(None)
    try:
        for i in range(316):
            image = frame(i / 60, xyz, mesh["tip"], plastic)
            writer.send(image.tobytes())
            if i == 315:
                image.save(ROOT / "preview.png")
    finally:
        writer.close()


if __name__ == "__main__":
    main()
