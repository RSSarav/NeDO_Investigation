# NeDO technical investigation

## Where to find the reports

| What you want to read | Report |
|---|---|
| Overall findings and recommendations | [Consolidated report](experiments/README.md) |
| Runtime speed and GPU memory | [Performance report](experiments/performance/README.md) |
| Two-way coupling and MuJoCo stability | [Coupling report](experiments/coupling/README.md) |
| Permanent deformation and paper creasing | [Plasticity report](experiments/plasticity/README.md) |
| Mesh resolution and convergence limits | [Convergence report](experiments/convergence/README.md) |

[Watch the combined simulation recording](experiments/overview/results/NeDO.mp4). Each experiment report links to its own recording and supporting measurements.

This repository contains performance, coupling, plasticity and mesh convergence experiments. Each experiment has a report, source code and recorded results. The upstream NeDO, Newton and Newton-Neural implementations are pinned as submodules.

After cloning, run `git submodule update --init --recursive`. The original example meshes are distributed separately by the NeDO authors.
