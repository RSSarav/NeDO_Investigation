"""Create the trace replay. Example: replay.py OUT -> OUT/contact.mp4."""

import argparse
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#142a3e"
GREEN = "#007568"
RED = "#bb431b"
BLUE = "#1a5299"
GREY = "#465f73"


@lru_cache
def font(size, bold):
    """Load one cached font. Example: 20, True -> 20 px bold face."""
    # Use locally shipped fonts to avoid network dependencies.
    name = "DejaVuSans-Bold" if bold else "DejaVuSans"
    return ImageFont.truetype(name + ".ttf", size)


def label(draw, xy, text, size=22, color=INK, bold=False, anchor="la"):
    """Draw legible text. Example: (10, 10), 'Pad' -> left label."""
    # A shared baseline keeps variable-width readouts aligned.
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def cross_section(draw, nodes, z_mm):
    """Plot a measured central slice. Example: z_mm=17 -> starting height."""
    # The grid has 21 by 6 by 21 nodes. Use its original medial plane.
    grid = nodes.reshape(21, 6, 21, 3)[10]
    mesh = np.stack((350 + 14 * grid[..., 0], 574 - 14 * grid[..., 2]), axis=-1)
    for i in range(5):
        strip = np.vstack((mesh[i], mesh[i + 1, ::-1]))
        draw.polygon([tuple(p) for p in strip], fill="#b6e6dc")
    for line in [*mesh, *mesh.transpose(1, 0, 2)]:
        draw.line([tuple(p) for p in line], fill=GREEN, width=2)
    draw.rectangle((69, 575, 631, 586), fill=INK)
    y = 574 - 14 * z_mm
    draw.rounded_rectangle((210, y - 70, 490, y + 70), radius=5, fill=BLUE)
    label(draw, (350, y), "100 g", 26, "white", True, "mm")


def plot(draw, t, curves, ceiling, top, left=790, width=520, height=126):
    """Plot sampled data. Example: time 25 ms -> rightmost point."""
    # Draw actual samples; dashed overlays make identical traces visible.
    for value in (0, ceiling / 2, ceiling):
        y = top + height * (1 - value / ceiling)
        draw.line((left, y, left + width, y), fill="#d5dfe6", width=2)
        label(draw, (left - 13, y), f"{value:g}", 17, GREY, anchor="rm")
    for data, color, thickness in curves:
        points = [(left + width * x / 25, top + height * (1 - y / ceiling))
                  for x, y in zip(t, data)]
        if len(points) > 1:
            draw.line(points, fill=color, width=thickness)
        for x, y in points:
            r = 3 if thickness < 5 else 6
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    for x in range(0, 26, 5):
        label(draw, (left + width * x / 25, top + height + 9), str(x), 16, GREY, anchor="ma")


def frame(i, xyz, data):
    """Render one measurement. Example: step 15 -> final comparison."""
    im = Image.new("RGB", (1440, 880), "#f3f6f8")
    draw = ImageDraw.Draw(im)
    label(draw, (54, 33), "Does the pad push back on the slider?", 40, INK, True)
    label(draw, (56, 96), "NeDO external rigid mode   /   MuJoCo slider   /   Slow replay of 15 physics steps", 22, GREY)
    t = data["time_s"][:i + 1] * 1000
    label(draw, (1380, 50), f"{t[-1]:05.2f} ms", 32, BLUE, True, "ra")
    draw.rounded_rectangle((45, 160, 655, 685), 16, fill="white")
    draw.rounded_rectangle((682, 160, 1395, 685), 16, fill="white")
    label(draw, (73, 182), "Pad cross section", 25, INK, True)
    cross_section(draw, xyz[i], data["z_m"][i] * 1000)
    depth = xyz[0, 10, 5, 10, 2] - xyz[i, 10, 5, 10, 2]
    label(draw, (72, 613), f"Center displacement   {depth:.3f} mm", 22, GREEN, True)
    label(draw, (72, 650), "Grid shows nodes. Contact radius is 1 mm.", 18, GREY)
    label(draw, (715, 183), "Upward force (N)", 25, INK, True)
    label(draw, (715, 226), f"NeDO export   {data['export_n'][i]:.2f} N", 20, RED, True)
    label(draw, (1050, 226), f"MuJoCo input   {data['applied_n'][i]:.2f} N", 20, BLUE, True)
    plot(draw, t, [(data["export_n"], RED, 5), (data["applied_n"], BLUE, 3)], 18, 268)
    label(draw, (715, 445), "Downward travel (mm)", 25, INK, True)
    tracks = [("free_z_m", RED, 9), ("z_m", BLUE, 3), ("held_z_m", GREEN, 3)]
    plot(draw, t, [((.017 - data[k]) * 1000, c, w) for k, c, w in tracks], 4, 522)
    for pos, text, color in [(715, "Free fall", RED), (878, "With pad", BLUE), (1050, "0.981 N control", GREEN)]:
        label(draw, (pos, 486), text, 19, color, True)
    label(draw, (1372, 658), "ms", 16, GREY, anchor="ra")
    # State exactly what this sample demonstrates.
    message = "The slider falls under gravity." if i < 9 else "The pad compresses. The slider still follows free fall."
    label(draw, (56, 729), message, 33, INK, True)
    label(draw, (56, 792), "The blue and orange travel curves overlap. A separately applied 0.981 N holds the slider still.", 23, GREY)
    return im


def main():
    """Encode measured states only. Example: 16 positions -> one slow MP4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    table = np.genfromtxt(out / "steps.csv", names=True, delimiter=",")
    data = {k: np.r_[.017 if k.endswith("z_m") else 0., table[k]] for k in table.dtype.names}
    xyz = np.load(out / "geometry.npz")["xyz"].reshape(16, 21, 6, 21, 3) * 1000
    # Hold samples rather than interpolating forces between steps.
    video = ff.write_frames(str(out / "contact.mp4"), (1440, 880), fps=24,
                            codec="libx264", quality=8, output_params=["-movflags", "+faststart"])
    video.send(None)
    for i in range(len(xyz)):
        image = frame(i, xyz, data)
        for _ in range(72 if i == 15 else 12):
            video.send(image.tobytes())
    video.close()
    image.save(out / "contact.png")


if __name__ == "__main__":
    main()
