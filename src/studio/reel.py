"""Assemble six films. Example: python src/studio/reel.py produces NeDO.mp4."""

from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2] / "experiments"
ORDER = ("shirt", "sheets", "ball", "contact", "fold", "beam")


def assemble():
    """Join the clips without re-encoding. Example: six MP4s produce one reel."""
    target = ROOT / "overview/results/NeDO.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Use a manifest so the order matches the experiment report.
    with tempfile.TemporaryDirectory() as folder:
        manifest = Path(folder) / "clips.txt"
        paths = [
            next(ROOT.glob(f"*/results/studio/{name}.mp4")) for name in ORDER
        ]
        manifest.write_text("".join(f"file '{path}'\n" for path in paths))
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )


if __name__ == "__main__":
    assemble()
