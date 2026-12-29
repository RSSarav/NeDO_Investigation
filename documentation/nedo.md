# Neural Deformable Optimizer (NeDO)

[Zhou et al., project page](https://zhoujingyu.com/nedo/) · [Paper](https://arxiv.org/abs/2612.31513) · [Standalone code](https://github.com/zhojyu/nedo) · [Newton-Neural pull request](https://github.com/newton-physics/newton-neural/pull/8) · Reviewed 2026-12-28

## What the network learns

NeDO iteratively minimizes the implicit Euler incremental potential. That same objective supplies the training loss without teacher trajectories. Each intermediate state permits numerical safeguards such as truncating updates to avoid penetration. Iteration count controls the tradeoff between runtime and convergence.

The authors report training on 15 single-layer garments and 56 motions in 98 minutes on one RTX 4090. They show transfer without retraining to layered cloth, robot manipulation and volumetric bodies.

## Evidence relevant to Sharpa

- **Volumetric demo** — The 114K-parameter network advances a ball with 2,068 vertices and 5,863 Stable Neo-Hookean tetrahedra. Defaults include Young’s modulus of 100 kPa, a 1/300 s step and five iterations.
- **Cloth benchmarks** — At equal elapsed time the authors report roughly 100× lower residual than VBD and 10,000× lower than Newton’s method. These ratios measure residual, not speedup. They also report zero intersections in tested sequences.

## Interpretation for agents

Newton’s method in the comparison is an optimization algorithm. The Newton-Neural link points to integration work. Check its revision and supported contacts before assuming SensorTactile compatibility.

Young’s modulus (Pa) and [hydroelastic stiffness](tactilesim.md) (Pa/m) have different dimensions. Copying the numerical value between models would invalidate the comparison. The ball demo supplies a test case, not a calibrated fingertip material.
