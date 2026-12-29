"""Review d3 trial repeatability. Example: review.py SERIES -> review.json."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

import report


def reference(path: Path) -> dict:
    """Take original snapshots. Example: 1200-step ball -> steps 60, 120, 1200."""
    # Check the reference completed before accepting its final frame.
    result = json.loads((path / "result.json").read_text())
    if result["status"] != "complete" or result["steps"] != result["total_steps"]:
        raise ValueError(path)
    with np.load(path / "rollout.npz") as data:
        frames = data["saved_steps"].tolist()
        xyz = data["positions"]
        return {str(k): xyz[frames.index(k)].copy()
                for k in (60, 120, result["steps"])}


def distances(pairs: list, step: str) -> list[float]:
    """Return RMS vertex distances. Example: uniform 0.001 m shift -> [1] mm."""
    values = []
    for left, right in pairs:
        # Reduce the three coordinates before averaging across vertices.
        delta = left[step] - right[step]
        values.append(float(np.sqrt(np.mean(np.sum(delta**2, axis=1))) * 1000))
    return sorted(values)


def review_scene(series: Path, name: str) -> dict:
    """Compare five trials and three stock runs. Example: sphere -> error ranges."""
    stock = series / (series / "reference.txt").read_text().strip()
    originals = [reference(root / name) for root in
                 (stock, series / "stock_repeat_1", series / "stock_repeat_2")]
    trials = []
    times = []
    gaps = []
    for index in range(1, 6):
        trial = series / name / str(index)
        status = json.loads((trial / "status.json").read_text())
        if "failure" in status:
            raise ValueError(status["failure"])
        with np.load(trial / "samples.npz") as data:
            trials.append(dict(data))
        windows = report.rows(trial / "windows.jsonl")[2:]
        times.extend(w["ms_step"] for w in windows)
        # Exclude process startup from this sampling interval diagnostic.
        samples = [r["ns"] for r in report.rows(trial / "memory.jsonl")
                   if windows[0]["start_ns"] <= r["ns"] <= windows[-1]["end_ns"]]
        gaps.extend(np.diff(samples) / 1e6)
    groups = dict(stock=list(combinations(originals, 2)),
                  timed=list(combinations(trials, 2)),
                  cross=[(a, b) for a in originals for b in trials])
    errors = {step: {key: distances(pairs, step) for key, pairs in groups.items()}
              for step in originals[0]}
    return dict(rms_mm=errors, total=len(times), over=sum(t > 100 / 30 for t in times),
                worst_ms=max(times), median_gap_ms=float(np.median(gaps)),
                max_gap_ms=float(max(gaps)))


def main(series: Path) -> None:
    """Write a review beside the report. Example: SERIES -> SERIES/review.json."""
    # Keep all pairwise comparisons for independent inspection.
    results = {name: review_scene(series, name) for name in report.SCENES}
    (series / "review.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
