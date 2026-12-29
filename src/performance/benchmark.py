"""Launch trials on d3. Example: benchmark.py results/smoke.ABC -> new report."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import pynvml as nv

import report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / "submodules/nedo"
PIN = "7fdfb8c074c44d8257089f992e37cb431ed58933"


def command(*args: str) -> str:
    """Read a checked command. Example: hostname -> d3."""
    # Surface command failures before requesting GPU work.
    return subprocess.check_output(args, text=True).strip()


def preflight(out: Path):
    """Verify the chosen GPU and sources. Example: two devices -> ValueError."""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise ValueError("Select one assigned physical GPU by full UUID")
    gpu = nv.nvmlDeviceGetHandleByUUID(uuid)
    git = ("git", "-C", str(REPO))
    if command(*git, "rev-parse", "HEAD") != PIN or command(*git, "status", "--porcelain"):
        raise RuntimeError("Expected a clean pinned standalone checkout")
    # Record the actual environment, including the executable and arguments.
    info = dict(uuid=uuid, gpu=nv.nvmlDeviceGetName(gpu), cpu=command("lscpu"),
                python=sys.version, executable=sys.executable, argv=sys.argv,
                source=PIN, packages={d.name: d.version for d in
                                      importlib.metadata.distributions()},
                driver=command("nvidia-smi"), modules=command(
                    "git", "-C", str(ROOT), "submodule", "status", "--", "submodules"))
    (out / "environment.json").write_text(json.dumps(info, indent=2))
    return gpu


def workloads(gpu, worker_pid: int = -1):
    """List compute jobs. Example: idle d3 MPS daemon alone -> empty list."""
    jobs = []
    for item in nv.nvmlDeviceGetComputeRunningProcesses(gpu):
        # Only exempt the standby service observed on d3 at 34 MiB.
        if (item.pid != worker_pid and item.usedGpuMemory == 35717120
                and nv.nvmlSystemGetProcessName(item.pid) == "nvidia-cuda-mps-server"):
            continue
        jobs.append(item)
    return jobs


def monitor(process, gpu, out: Path) -> dict:
    """Poll process memory. Example: one 1 MiB sample -> peak_bytes 1048576."""
    peak = baseline = 0
    baseline_taken = False
    with (out / "memory.jsonl").open("x") as stream:
        while process.poll() is None:
            # Match the worker PID and reject concurrent compute workloads.
            ready = (out / "ready").exists()
            for item in workloads(gpu, process.pid):
                if item.pid != process.pid:
                    raise RuntimeError("Another compute process appeared on GPU")
                used = item.usedGpuMemory
                if used is None or used > nv.nvmlDeviceGetMemoryInfo(gpu).total:
                    raise RuntimeError("NVML process memory unavailable")
                print(json.dumps(dict(ns=time.monotonic_ns(), size=used)),
                      file=stream, flush=True)
                peak = max(peak, used)
                if ready and not baseline_taken:
                    baseline = used
                    baseline_taken = True
                    (out / "sampled").touch()
            time.sleep(0.01)
    if process.returncode or not baseline_taken:
        raise RuntimeError(f"Worker exit {process.returncode}, see worker.log")
    stats = dict(peak_bytes=peak, baseline_bytes=baseline)
    try:
        # Driver accounting is optional and does not require changing GPU settings.
        account = nv.nvmlDeviceGetAccountingStats(gpu, process.pid)
        if peak <= account.maxMemoryUsage <= nv.nvmlDeviceGetMemoryInfo(gpu).total:
            stats["accounting_bytes"] = account.maxMemoryUsage
    except nv.NVMLError:
        pass
    return stats


def launch(name: str, out: Path, gpu) -> dict:
    """Run one serial worker. Example: sphere -> memory and wall times."""
    if workloads(gpu):
        raise RuntimeError("Selected GPU already has a compute process")
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    args = [sys.executable, str(HERE / "trial.py"), name, str(out)]
    start = time.monotonic_ns()
    with (out / "worker.log").open("x") as log:
        process = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            stats = monitor(process, gpu, out)
        finally:
            # Never leave an orphan competing with the next trial.
            if process.poll() is None:
                process.kill()
                process.wait()
    return dict(stats, launch_ns=start, wall_s=(time.monotonic_ns() - start) / 1e9)


def compare(out: Path, stock: Path) -> dict:
    """Compute displacement errors. Example: identical snapshots -> zero RMS."""
    errors = {}
    with np.load(stock / "rollout.npz") as reference, np.load(out / "samples.npz") as samples:
        # Read the compressed trajectory only once.
        positions = reference["positions"]
        frames = reference["saved_steps"].tolist()
        if int(samples.files[-1]) != frames[-1]:
            raise ValueError("Different rollout lengths")
        for key in samples.files:
            delta = samples[key] - positions[frames.index(int(key))]
            distances = np.linalg.norm(delta, axis=1) * 1000
            if not np.isfinite(distances).all():
                raise ValueError("Invalid reference comparison")
            errors[key] = dict(rms_mm=float(np.sqrt(np.mean(distances**2))),
                               max_mm=float(distances.max()))
    return errors


def series(stock: Path, out: Path) -> None:
    """Run five rounds. Example: three scenes -> fifteen status files."""
    gpu = preflight(out)
    for name in report.SCENES:
        result = json.loads((stock / name / "result.json").read_text())
        if result["status"] != "complete" or result["case"] != name:
            raise ValueError(f"Invalid stock run for {name}")
        metrics = report.rows(stock / name / "metrics.jsonl")
        if not any(m["energy"].get("body_contact", 0) > 0 for m in metrics):
            raise ValueError(f"No sampled body contact in stock {name}")
        if any(v for m in metrics for k, v in m.items() if k.endswith("_dropped_last_query")):
            raise ValueError(f"Dropped contacts in stock {name}")
    for number, name in report.schedule():
        trial = out / name / str(number)
        trial.mkdir(parents=True)
        print(trial, flush=True)
        # Keep failures separate from usable timing samples.
        status = {}
        try:
            status.update(launch(name, trial, gpu))
            device = json.loads((trial / "device.json").read_text())
            status["setup_s"] = (device["loaded_ns"] - status["launch_ns"]) / 1e9
            status["errors"] = compare(trial, stock / name)
            status.update(report.metrics(trial))
        except Exception:
            status["failure"] = traceback.format_exc()
        (trial / "status.json").write_text(json.dumps(status, indent=2))
    report.summarize(out)


def main() -> None:
    """Parse the reference directory. Example: results/smoke.X -> unique series."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    stock = parser.parse_args().stock.resolve()
    if platform.node().split(".")[0] != "d3":
        parser.error("Run on d3")
    # Allocate a fresh results directory without overwriting earlier trials.
    results = ROOT / "experiments/performance/results"
    results.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="task1.", dir=results))
    (out / "reference.txt").write_text(os.path.relpath(stock, out) + "\n")
    print(out, flush=True)
    nv.nvmlInit()
    try:
        series(stock, out)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
