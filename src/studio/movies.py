"""Render studio films. Example: python src/studio/movies.py fold -> fold.mp4."""

import sys

import imageio_ffmpeg
import numpy as np
from PIL import ImageDraw, ImageFont

import scenes
from stage import Stage

# Each record gives the report, screen title and poster frame.
FILMS = {
    "fold": ("plasticity", "Does paper remember a fold?", 416),
    "contact": ("coupling", "Does the pad push back?", 180),
    "beam": ("convergence", "How far does the tip drop?", 50),
    "shirt": ("performance", "Robot folding a shirt", 122),
    "sheets": ("performance", "Five layers of fabric", 100),
    "ball": ("performance", "Soft ball impact", 131),
}
COST = {
    "shirt": ("0.20", "746"),
    "sheets": ("0.81", "914"),
    "ball": ("2.18", "2,572"),
}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
TITLE = ImageFont.truetype(FONT + "-Bold.ttf", 44)
BODY = ImageFont.truetype(FONT + ".ttf", 36)
SMALL = ImageFont.truetype(FONT + "-Bold.ttf", 26)


def labels(name, frame, data, detail):
    """Return phase and readings. Example: fold frame 0 -> two flat sheets."""
    if name == "fold":
        phase = (
            "Imposed fold"
            if frame < 60
            else "Held"
            if frame < 75
            else "Released"
        )
        if detail:
            phase = "Release replay   /   ⅛ speed"
        a, b = [np.interp(frame, np.arange(len(d)), d) for d in data.T]
        return (
            phase,
            f"NeDO sheet     {a:.1f}°",
            f"Separate plastic model     {b:.1f}°",
        )
    if name == "beam":
        a, b = data[int(frame)]
        return (
            f"{frame / 120:.2f} s",
            f"15 iterations     {a:.1f} mm",
            f"400 iterations     {b:.1f} mm",
        )
    if name == "contact":
        # Interpolate both force traces at the same time as the pad geometry.
        a, b = [
            np.interp(frame, np.arange(16), np.r_[0, data[k]])
            for k in ("export_n", "applied_n")
        ]
        return (
            f"{frame / 0.6:.2f} ms",
            f"Pad reports     {a:.3f} N",
            f"MuJoCo receives     {b:.3f} N",
        )
    cost, memory = COST[name]
    speed = "3× playback" if name == "shirt" else "1× playback"
    return (
        "Impact replay   /   ⅙ speed" if detail else speed,
        f"{cost} s to simulate 1 second",
        f"Peak GPU memory     {memory} MiB",
    )


def annotate(image, name, labels_for_frame):
    """Draw two readings. Example: RGB frame -> captioned RGB frame."""
    phase, left, right = labels_for_frame
    draw = ImageDraw.Draw(image, "RGBA")
    # Keep the central image clear for the moving meshes.
    draw.rectangle((0, 0, 1920, 100), fill=(11, 24, 39, 225))
    draw.text((52, 50), "NeDO", font=SMALL, anchor="lm", fill="#9fe3ed")
    draw.text((180, 50), FILMS[name][1], font=TITLE, anchor="lm", fill="white")
    draw.text((1865, 50), phase, font=BODY, anchor="rm", fill="white")
    draw.rectangle((0, 974, 1920, 1080), fill=(11, 24, 39, 239))
    for x, label in [(480, left), (1440, right)]:
        draw.text((x, 1026), label, font=BODY, anchor="mm", fill="white")
    draw.line((960, 999, 960, 1055), fill="#678399", width=2)
    return image


def shots(name):
    """Choose source poses. Example: contact -> 181 images over 25 ms."""
    # Revisit the release and first impact with a second camera.
    if name == "fold":
        yield False, range(316)
        yield True, np.linspace(75, 105, 121)
        return
    if name == "ball":
        yield False, range(121)
        yield True, np.linspace(9, 20, 67)
        return
    yield (
        False,
        {
            "shirt": range(0, 1015, 3),
            "sheets": range(181),
            "contact": np.linspace(0, 15, 181),
            "beam": range(241),
        }[name],
    )


def images(name):
    """Stream lit frames. Example: beam -> 241 annotated images."""
    for detail, frames in shots(name):
        stage = Stage(1920, 12)
        prepare = getattr(scenes, name)
        data = prepare(stage, True) if detail else prepare(stage)
        stage.build()
        # Evaluate the 3D surfaces before compositing the measurements.
        for frame in frames:
            values = labels(name, frame, data, detail)
            yield annotate(stage.render(frame), name, values)


def encode(name):
    """Encode a clip. Example: shirt -> shirt.jpg and shirt.mp4."""
    report, _, poster = FILMS[name]
    folder = scenes.ROOT / report / "results/studio"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.mp4"
    temp = path.with_suffix(".partial.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(temp),
        (1920, 1080),
        fps=30,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=[
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for index, image in enumerate(images(name)):
            if index == poster:
                image.save(path.with_suffix(".jpg"), quality=94)
            if index % 60 == 0:
                print(name, index, flush=True)
            writer.send(image.tobytes())
        # Leave the last readings visible for one second.
        for _ in range(30):
            writer.send(image.tobytes())
    finally:
        writer.close()
    temp.replace(path)


if __name__ == "__main__":
    for film in sys.argv[1:] or FILMS:
        encode(film)
