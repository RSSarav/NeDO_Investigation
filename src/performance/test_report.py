"""Offline tests. Example: unittest discovery -> five synthetic checks."""

import json
from pathlib import Path
import tempfile
import unittest

import report


class ReportTest(unittest.TestCase):
    """Check aggregation without CUDA. Example: invalid time -> rejected."""

    def test_rates(self):
        """Check conversion. Example: 2.5 ms -> 400 steps/s and 80 FPS."""
        # Verify the distinction between steps and frame equivalents.
        rates = report.rates(2.5, 1 / 300)
        self.assertEqual(rates["steps_s"], 400)
        self.assertAlmostEqual(rates["fps"], 80)
        self.assertAlmostEqual(rates["rtf"], 4 / 3)

    def test_invalid(self):
        """Check invalid timing. Example: 0 ms -> ValueError."""
        # Avoid infinite reported throughput.
        with self.assertRaises(ValueError):
            report.rates(0, 1 / 300)

    def test_schedule(self):
        """Check rotation. Example: 5 rounds -> 15 distinct trials."""
        # Check each scene appears once per round.
        jobs = list(report.schedule())
        self.assertEqual(len(jobs), 15)
        self.assertEqual(len(set(jobs)), 15)
        self.assertEqual([jobs[i][1] for i in (0, 3, 6)], list(report.SCENES))

    def test_windows(self):
        """Check phase isolation. Example: warm peak 9 MiB -> timed peak 2 MiB."""
        with tempfile.TemporaryDirectory() as folder:
            trial = Path(folder)
            (trial / "device.json").write_text(json.dumps(dict(dt=1 / 300)))
            # Insert larger observations in warm-up and between timed windows.
            windows = [dict(start_ns=i * 100, end_ns=i * 100 + 50,
                            ms_step=100 if i < 2 else 2, step=30 * (i + 1),
                            speed_max=1, graph_changed=False, warmup=i < 2)
                       for i in range(4)]
            samples = [dict(ns=t, size=m * 2**20)
                       for t, m in [(10, 9), (210, 2), (270, 8), (310, 1)]]
            for name, items in (("windows", windows), ("memory", samples)):
                (trial / f"{name}.jsonl").write_text("\n".join(map(json.dumps, items)))
            result = report.metrics(trial)
            self.assertEqual(result["steady_peak_mib"], 2)
            self.assertEqual(result["ms"], 2)

    def test_failure(self):
        """Check exclusion. Example: failed Franka -> 0/5 completed."""
        with tempfile.TemporaryDirectory() as folder:
            # A partial trial must never count toward the median.
            trial = Path(folder) / "franka/1"
            trial.mkdir(parents=True)
            (trial / "status.json").write_text('{"failure":"OOM","ms":0.1}')
            report.summarize(Path(folder))
            self.assertIn("|franka|0/5|", (Path(folder) / "report.md").read_text())
