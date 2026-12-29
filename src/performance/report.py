"""Summarize Task 1 data. Example: summarize(series) -> report.md and SVGs."""

import json
from pathlib import Path
from statistics import median

import numpy as np

SCENES = ("franka", "sphere", "squishy-ball")
# Table 4 reports average milliseconds per physics step and effective FPS.
PAPER = {"franka": (1.49, 134.04), "sphere": (2.99, 66.81),
         "squishy-ball": (28.00, 7.14)}


def schedule():
    """Rotate the starting scene. Example: round two -> sphere first."""
    for index in range(5):
        # Keep all three scenes in every round.
        offset = index % len(SCENES)
        for name in SCENES[offset:] + SCENES[:offset]:
            yield index + 1, name


def rates(ms: float, dt: float) -> dict:
    """Convert cost to throughput. Example: 2.5 ms at 300 Hz -> 80 FPS."""
    if ms <= 0 or dt <= 0:
        raise ValueError("Timings must be positive")
    # Convert simulated seconds per second to 60 Hz frame equivalents.
    rtf = 1000 * dt / ms
    return dict(ms=ms, steps_s=1000 / ms, rtf=rtf, fps=60 * rtf)


def rows(path: Path) -> list[dict]:
    """Read newline records. Example: one JSON object -> one dictionary."""
    # Preserve time order for the traces.
    return [json.loads(line) for line in path.read_text().splitlines()]


def plot(path: Path, x, y, label: str) -> None:
    """Plot an elapsed-time series. Example: [0, 1], [2, 3] -> SVG line."""
    high = max(y) or 1
    # Use zero-based axes and show the actual endpoint values.
    points = " ".join(f"{76 + 684*t/x[-1]:.2f},{218 - 170*v/high:.2f}"
                      for t, v in zip(x, y))
    path.write_text(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 270">
<rect width="800" height="270" fill="white"/>
<g font-family="sans-serif" font-size="14" fill="#12334a">
<text x="76" y="24">{label}</text><text x="5" y="52">{high:.2f}</text>
<text x="54" y="221">0</text><text x="76" y="244">0</text>
<text x="700" y="244">{x[-1]:.2f} s</text>
<path d="M76 48V218H760" stroke="#789" fill="none"/>
<polyline points="{points}" fill="none" stroke="#00796b" stroke-width="1.5"/>
</g></svg>""")


def metrics(trial: Path) -> dict:
    """Analyze synchronized windows. Example: 40 rows -> 38 timed windows."""
    device = json.loads((trial / "device.json").read_text())
    windows = rows(trial / "windows.jsonl")
    timed = [w for w in windows if not w["warmup"]]
    if not timed or timed[0]["step"] != 90 or not any(w["speed_max"] for w in timed):
        raise ValueError("Missing steady simulation or motion")
    costs = [w["ms_step"] for w in timed]
    memory = rows(trial / "memory.jsonl")
    times = np.array([m["ns"] for m in memory], dtype=np.int64)
    sizes = np.array([m["size"] for m in memory]) / 2**20
    # Restrict steady memory to observations inside actual timed windows.
    starts = np.array([w["start_ns"] for w in timed])
    ends = np.array([w["end_ns"] for w in timed])
    inside = np.searchsorted(starts, times, "right") > np.searchsorted(ends, times)
    if not inside.any():
        raise ValueError("No NVML observations during timed work")
    plot(trial / "speed.svg", (ends - starts[0]) / 1e9, costs,
         "Mean ms/step per 30 steps against wall time after warm-up")
    plot(trial / "memory.svg", (times - times[0]) / 1e9, sizes,
         "Process VRAM in MiB against wall time since first sample")
    result = rates(float(np.mean(costs)), device["dt"])
    return dict(result, windows=len(costs), p95_ms=float(np.percentile(costs, 95)),
                max_ms=max(costs), slowest_end_step=timed[int(np.argmax(costs))]["step"],
                over_budget_fraction=float(np.mean(np.array(costs) > device["dt"] * 1000)),
                steady_peak_mib=float(max(sizes[inside])),
                max_sample_gap_ms=float(max(np.diff(times)) / 1e6),
                warmup_s=sum(w["end_ns"] - w["start_ns"] for w in windows[:2]) / 1e9,
                graph_changes=sum(w["graph_changed"] for w in timed))


def summarize(out: Path) -> None:
    """Write the review table. Example: failed trial -> fewer than 5 complete."""
    # Identify the GPU from measurements, including for historical runs.
    devices = {json.loads(p.read_text())["gpu"] for p in out.glob("*/*/device.json")}
    hardware = ", ".join(sorted(devices)) or "No device record"
    lines = ["**Objective:** We want to measure the speed and memory required for each scene.", "",
             "**Method:** We do this by running Experiment 1 to time a shirt fold, "
             "Experiment 2 to measure delays during layered contact and Experiment 3 "
             "to measure a solid ball impact. Each scene has five scheduled trials.", "",
             "# Standalone NeDO measurements", "", f"GPU — {hardware}", "",
             "Read the [experiment summary](../../README.md) for interpretation. "
             "A real-time factor (RTF) of 1 means the simulation keeps pace. "
             "Effective FPS counts 60 Hz intervals of motion computed per second.",
             "Each window covers 100 ms of motion. P95 is the cost that 95% of windows met or beat within a trial. We report medians across trials.",
             "VRAM columns show the largest sampled values across completed trials.", "",
             "|Scene|Complete|ms/step (range)|P95 ms|Steps/s|RTF|60 Hz FPS|Process MiB|Timed MiB|",
             "|---|---|---|---|---|---|---|---|---|"]
    details = []
    comparison = ["", "## Comparison with [NeDO Table 4](https://zhoujingyu.com/nedo.pdf#page=18)", "",
                  "The authors used an RTX 4090. See the [experiment notes](../../README.md) "
                  "for configuration differences. Table 4 gives no VRAM baseline.",
                  "A negative time difference means fewer milliseconds per step. "
                  "Incomplete series are excluded from this comparison.", "",
                  "|Scene|Measured ms|Paper ms|Time difference|Measured FPS|Paper FPS|Real-time pace|",
                  "|---|---|---|---|---|---|---|"]
    for name in SCENES:
        # Preserve all failure records while excluding their timings.
        valid = []
        for path in sorted((out / name).glob("*/status.json")):
            row = json.loads(path.read_text())
            link = path.relative_to(out)
            if "failure" in row:
                details.append(f"- [{link}]({link}) failed")
                continue
            valid.append(row)
            error = max(e["max_mm"] for e in row["errors"].values())
            increment = (row["peak_bytes"] - row["baseline_bytes"]) / 2**20
            details.append(f"- [{link}]({link}) · largest vertex difference from reference {error:.4g} mm · "
                           f"{row['over_budget_fraction']:.1%} of windows behind real time · "
                           f"peak above context {increment:.1f} MiB · "
                           f"[speed]({link.parent}/speed.svg) · [VRAM]({link.parent}/memory.svg)")
        if not valid:
            lines.append(f"|{name}|0/5|—|—|—|—|—|—|—|")
            continue
        costs = [r["ms"] for r in valid]
        values = [median(r[k] for r in valid) for k in ("p95_ms", "steps_s", "rtf", "fps")]
        peak = max(r["peak_bytes"] for r in valid) / 2**20
        steady = max(r["steady_peak_mib"] for r in valid)
        if len(valid) == 5:
            paper_ms, paper_fps = PAPER[name]
            pace = "Meets average budget" if values[2] >= 1 else "Below real time"
            comparison.append(f"|{name}|{median(costs):.3f}|{paper_ms:.2f}|"
                              f"{median(costs) / paper_ms - 1:+.1%}|"
                              f"{values[3]:.2f}|{paper_fps:.2f}|{pace}|")
        lines.append(f"|{name}|{len(valid)}/5|{median(costs):.3f} "
                     f"({min(costs):.3f}–{max(costs):.3f})|"
                     + "|".join(f"{v:.2f}" for v in values) + f"|{peak:.1f}|{steady:.1f}|")
    content = lines + comparison + ["", "## Trial records", ""] + details
    (out / "report.md").write_text("\n".join(content) + "\n")
