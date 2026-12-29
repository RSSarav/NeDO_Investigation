"""Analyze archived probes. Example: summarize.py -> summary.csv and mesh.svg."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "experiments/convergence/results"


def compare(rows, reference):
    """Return peak and RMS errors. Example: identical motion -> (0, 0)."""
    # Match physical times using integer step numbers for a common timestep.
    ref = np.asarray(reference)[:, 1]
    diffs = np.asarray([abs(row[1] - ref[row[0] - 1]) for row in rows])
    return float(diffs.max()), float(np.sqrt(np.mean(diffs**2)))


def summarize(path: Path) -> dict:
    """Read a GPU result. Example: inverted case -> time and minimum volume ratio."""
    data = json.loads(path.read_text())
    r, e, contrast, it, hz, steps, *rep = data["case"].split(",")
    values = data["samples"]
    row = dict(case=path.stem, vertices=data["vertices"], cell_mm=25 / int(r),
               E_Pa=float(e), ratio=contrast, iterations=int(it), Hz=int(hz),
               steps=int(steps), status=data["status"], last_step=data["last_step"],
               min_J=min((v[2] for v in values), default=None),
               tip_mm=values[-1][1] if values else None, peak_mm=None, rms_mm=None,
               final_mean_vertex_mm=None, fine_peak_mm=None)
    if (float(e) == 1e6 and contrast == "1" and int(steps) * 10 == int(hz)
            and data["status"] == "complete" and 960 % int(hz) == 0):
        fine = json.loads((ROOT / "ref_4_1e6_960_96.json").read_text())["samples"]
        step_ratio = 960 // int(hz)
        row["fine_peak_mm"] = compare(values, fine[step_ratio-1::step_ratio])[0]
    # Compare only trajectories with a matching material, timestep and duration.
    suffix = "" if contrast == "1" else "_" + contrast
    ref = ROOT / f"ref_{r}_{e}_{hz}_{steps}{suffix}.json"
    if ref.exists() and data["status"] == "complete":
        row["peak_mm"], row["rms_mm"] = compare(values, json.loads(ref.read_text())["samples"])
        if path.with_suffix(".npy").exists():
            delta = np.load(path.with_suffix(".npy")) - np.load(ref.with_suffix(".npy"))
            row["final_mean_vertex_mm"] = float(1000 * np.linalg.norm(delta, axis=1).mean())
    return row


def figure(rows: dict) -> None:
    """Draw matched-mesh errors. Example: 1 MPa cases -> mesh.svg."""
    # Use a shared linear axis in millimeters and direct numeric labels.
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="425" '
             'viewBox="0 0 820 425" font-family="sans-serif" fill="#183345">',
             '<rect width="820" height="425" fill="white"/>',
             '<text x="24" y="36" font-size="23" font-weight="bold">Finer meshes need more solver work</text>',
             '<text x="24" y="63">Peak tip error in the first 100 ms · 1 MPa beam · 120 steps/s</text>',
             '<text x="24" y="99" fill="#b94a22">■ 15 iterations</text>',
             '<text x="200" y="99" fill="#006f75">■ 960 iterations</text>',
             '<text x="440" y="99">Dashed line = 1 mm target</text>']
    for index, level in enumerate([1, 2, 4]):
        y = 132 + index * 85
        parts.append(f'<text x="24" y="{y+25}">{25/level:g} mm cells</text>')
        for offset, it, color in [(0, 15, "#b94a22"), (30, 960, "#006f75")]:
            error = rows[f"{level}_1e6_1_{it}_120_12"]["peak_mm"]
            w = 13 * error
            parts.append(f'<rect x="165" y="{y+offset}" width="{w}" height="19" fill="{color}"/>')
            parts.append(f'<text x="{175+w}" y="{y+offset+16}">{error:.2f} mm</text>')
    parts.append('<path d="M178 116V365" stroke="#163449" stroke-dasharray="4 4"/>')
    parts.append('<text x="24" y="398">Each bar compares NeDO with a separate nonlinear solve on the same mesh.</text></svg>')
    (ROOT / "mesh.svg").write_text("\n".join(parts))


def main() -> None:
    """Write all measured cases. Example: two probes -> two rows plus header."""
    # Raw files keep the per-step trajectories and individual repeats.
    rows = {path.stem: summarize(path) for path in sorted(ROOT.glob("[0-9]*.json"))}
    with (ROOT / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    figure(rows)


if __name__ == "__main__":
    main()
