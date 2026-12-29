**Objective:** We want to know how finely to divide a simulated beam so that NeDO predicts its movement to within 1 mm, and when those predictions become unreliable.

**Method:** We do this by running Experiment 1 to compare four mesh sizes, Experiment 2 to test increasingly stiff beams, Experiment 3 to find when a beam with alternating soft and stiff sections breaks down numerically, and Experiment 4 to compare our results with the NeDO paper.

# How fine does the mesh need to be?

**Start with 12.5 mm cells for this beam.** We clamped one end of a beam and watched the free end drop under gravity. We asked whether NeDO could predict the tip’s position to within 1 mm of an independent calculation throughout the first tenth of a second.

The beam was 400 mm long, 50 mm wide and 50 mm thick, with uniform stiffness of 1 MPa. A mesh is the set of small pieces used to represent it. A 12.5 mm cell divides the thickness into four equal parts.

| Question | What we found |
|---|---|
| How much detail was enough? | **12.5 mm** was the largest cell size we tested that passed. The worst error was **0.50 mm**. With 25 mm cells it was 3.10 mm. |
| Which mesh was most accurate? | **8.33 mm** cells gave the lowest peak error, about **0.16 mm**. Going finer to 6.25 mm increased it to 0.57 mm. |
| What settings produced those results? | NeDO advanced the simulation **960 times per second** and refined its prediction **240 times per step**. Each refinement is called an iteration. |
| Did we find a maximum mesh size? | No. A mesh with **539,601 vertices** ran for 12 steps without any pieces turning inside out. That short run cannot establish long-term stability or accuracy. |

## Why can a finer mesh give a worse answer?

At each step, NeDO estimates where the beam will move and then revises that estimate. **Convergence** means those revisions bring the prediction close to a solution that balances the forces. Smaller cells give NeDO more equations to solve. With the same number of revisions, it can run out of iterations before reaching an accurate answer.

We checked this separately by asking NeDO and an independent solver to use **identical meshes** at 120 steps per second. This isolates how well NeDO solved each mesh. The table in Experiment 1 instead compares every mesh to one common, finer reference.

| Cell width | Largest tip error with 15 iterations per step | With 960 iterations per step |
|---|---:|---:|
| 25 mm | 11.33 mm | 0.046 mm |
| 12.5 mm | 29.96 mm | 0.184 mm |
| 6.25 mm | 39.32 mm | 2.267 mm |

With 15 iterations, the finest mesh gave the largest error. Even after increasing the number of iterations 64-fold, the finest mesh still missed our 1 mm target at this update rate.

## What failure looks like

- **A plausible-looking but wrong result.** For a very stiff 1 GPa beam, NeDO predicted 17.45 mm of movement in the first run. The reference predicted 0.094 mm. That is about **186 times too much bending**, even though the program kept running.
- **Physically invalid geometry.** When alternating sections of the beam were 400 times as stiff as their neighbors, small pieces turned inside out in **one of three trials**. At 425 times the stiffness, this happened in **all three trials**.

Both examples used 120 steps per second and 15 iterations per step. These limits depend on the object and solver settings. **For a robot fingertip, repeat the test with its actual shape, material and contact forces before choosing a mesh.**

## What we tested

We ran 230 NeDO trials on an NVIDIA RTX 6000 Ada. Of these, 200 finished and 30 stopped because a small solid element turned inside out. We also ran 50 independent reference calculations and 18 checks of the force balance after the first step.

## Experiment 1 results — Find a useful mesh size

A 400 × 50 × 50 mm beam starts horizontal, fixed at one end. Gravity bends the free end. We measure how far its center moves down at each sampled time. We compare this motion with an independent nonlinear finite element solution using 6.25 mm cells and 960 steps/s. The table gives the largest absolute difference across the first 100 ms. Ranges cover three repeats except for the coarse screening case.

| Cell width | Vertices | Tetrahedra | 480 steps/s, 480 iterations | 960 steps/s, 240 iterations |
|---|---:|---:|---:|---:|
| 25 mm | 153 | 384 | 2.885 mm | 3.099 mm |
| 12.5 mm | 825 | 3,072 | 0.973–0.975 mm | 0.499–0.500 mm |
| 8.33 mm | 2,401 | 10,368 | 0.535–0.541 mm | 0.142–0.156 mm |
| 6.25 mm | 5,265 | 24,576 | 0.434–0.445 mm | 0.565–0.568 mm |

Both schedules spend 230,400 iterations per simulated second. More frequent updates gave a larger margin on the 12.5 mm grid. The 8.33 mm grid had the smallest observed error on that schedule. Finer meshes can increase solver error enough to offset the benefit of smaller elements.

**How certain is the cutoff?** Independent 12.5 mm solutions at 960 and 1,920 steps/s differed by up to 0.262 mm, slightly above the proposed 0.25 mm sensitivity check. At 480 steps/s the 8.33 and 6.25 mm reference solutions differed by 0.148 mm. The 12.5 mm recommendation is a measured operating point for this discrete benchmark. A continuum-accuracy guarantee or ball-contact threshold would require further validation.

![Peak error for the 1 MPa beam at 120 steps per second, at two iteration budgets](results/mesh.svg)

The plot shows the same-mesh comparison from the opening summary. It uses 120 updates per second, so its errors differ from the faster schedules in the table above.

## Experiment 2 results — Distinguish excessive stiffness from numerical blow-up

We swept uniform Young's modulus from 10 kPa to 1 GPa. At 25 mm, 120 steps/s and 15 iterations, three repeat trials at 190 kPa had peak errors of 0.931–0.991 mm. Three at 200 kPa had errors of 1.141–1.263 mm. This brackets a **local accuracy transition** for this setup. It is not a universal material limit.

At 1 GPa, after 100 ms, the reference moved only **0.094 mm**. NeDO predicted **17.45 mm** in the first trial. The three repeats spanned 17.45–17.76 mm. The beam remained finite. Increasing from 15 to 960 iterations reduced peak error from 17.36 to 0.718 mm at 120 steps/s. Even 0.718 mm is large relative to the actual deflection. Our first-step force imbalance was still 10.83 times the applied free-node weight norm at 960 iterations, compared with 0.004 at 1 MPa. These observations show incomplete convergence despite a finite trajectory.

**High-resolution stress test.** With 539,601 vertices and 3,072,000 tetrahedra, the 1 GPa case at 15 iterations and the 1 MPa case at 10 iterations both completed 12 steps without observed inversion. Their lowest signed volume ratios were 0.888 and 0.481. No uniform-material test produced a nonfinite trajectory. The short test does not establish long-run stability or accuracy at this resolution. [NeDO Figure 26](https://zhoujingyu.com/nedo.pdf#page=9) reports about 12% excess length at roughly 501,000 vertices with 10 iterations. The authors measure length on a different mesh, so our results cannot reproduce that percentage.

## Experiment 3 results — Find when a tetrahedron turns inside out

We fixed the soft segments at 10 kPa, increased stiffness in alternate segments and checked signed volume after every step for two seconds or until the first inversion. The mesh used 12.5 mm cells, 120 steps/s and 15 iterations. A negative volume means at least one element flipped orientation and its geometry is invalid.

| Stiff-to-soft ratio | Inverted runs | First inversion |
|---|---:|---|
| 300, 350 and 375 | 0 of 3 at each ratio | None within 2 s |
| 400 | 1 of 3 | 1.592 s |
| 425 | 3 of 3 | 1.225–1.433 s |
| 450 | 3 of 3 | 0.700–0.858 s |
| 500 | 3 of 3 | 0.367–0.425 s |

The onset varied across repeated runs. In three additional 1,000:1 probes the 25 mm beam retained valid orientation through 0.4 s, while the 12.5, 6.25 and 3.125 mm beams inverted within 10–12 steps. A separate independent 12.5 mm reference completed the first 12 steps at 1,000:1 with positive element volumes. Raising NeDO to 60 iterations prevented observed inversion in all three 12.5 mm repeats over two seconds. This checks geometry only. It does not certify accuracy. The released beam has collision stiffness and Divide and Truncate disabled.

## Experiment 4 results — Compare to the published stiffness-ratio beam

[Watch both beams bend at quarter speed](results/studio/beam.mp4)

[![Two striped beams after the same amount of simulated time](results/studio/beam.jpg)](results/studio/beam.mp4)

Each stripe is 100 times stiffer or softer than its neighbor. We reran the same beam with 15 and 400 rounds of calculation per step, saving every step. The display measures how far the center of the free end has fallen. At 0.42 seconds, it had dropped about **252 mm** on the left and **396 mm** on the right. By two seconds the tips were nearly level. Looking only at the final pose would hide how differently the two beams moved. The table below measures error across the whole beam against a separate reference calculation.

We matched the released 100:1 configuration and computed mean Euclidean distance over all 153 vertices at two seconds against our independent Newton solve. [Figure 27a](https://zhoujingyu.com/nedo.pdf#page=11) supplies mean errors but leaves the comparison time unclear.

| Iterations per step | Paper | Measured final mean vertex error |
|---:|---:|---:|
| 5 | 5.7 mm | 80.11 mm |
| 10 | 3.1 mm | 20.79 mm |
| 15 | 1.0 mm | 5.31 mm |
| 400 | Unreported | 0.178 mm |

We reproduced the downward trend but could not match the published values. At 15 iterations the peak tip error during the swing reached 142.02 mm even though the final mean vertex error was much smaller. A final snapshot can miss an inaccurate trajectory.

## Evidence and scope

- [Trial summary](results/summary.csv) contains one row per NeDO trial. The same-grid error columns use matching material, timestep and mesh. The fine-grid column uses the common 6.25 mm, 960 steps/s reference. Blank entries indicate no matching reference or a stopped run. [Force diagnostics](results/residual.csv) evaluate the first accepted displacement against a double-precision reconstruction of the incremental force equation.
- [GPU sweep](../../src/convergence/sweep.py) uses standalone NeDO revision `7fdfb8c`, the released pretrained network and [beam template](../../submodules/nedo/examples/configs/beam-stiffness-ratio.yaml). The fixed end, 1,000 kg/m³ density, 0.3 Poisson ratio, 8/s damping and 9.81 m/s² gravity remain fixed. The template uses the unshifted Lamé parameter. Jobs used fresh states under a shared GPU lock. Samples are taken every step in short and dense trials and every four steps in other long trials.
- [Independent solver](../../src/convergence/reference.py) reconstructs the six-tetrahedra subdivision, lumped mass, exponential damping, stable neo-Hookean stress and implicit Euler equation in float64. It solves free degrees of freedom by Newton iterations with a periodically refreshed analytic tangent. High-contrast cases above 100 refresh every iteration. The largest accepted force residual norm across the references was below 10⁻⁷ N. A first high-contrast attempt inverted a trial Newton iterate with a stale tangent. Refreshing at each iteration resolved it.
- [Analysis](../../src/convergence/summarize.py) regenerates the CSV and figure. A GPU case name encodes refinement factor, soft modulus in Pa, stiffness ratio, iterations, steps/s, step count and optional repeat tag. Reference files start with `ref_` and encode factor, modulus, steps/s, steps and optional ratio. Results apply to the tested standalone cantilever. No threshold for cloth, contact, MuJoCo coupling or the other neural implementation follows from this test.
