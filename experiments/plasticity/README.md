**Objective:** We want to know whether the released NeDO solvers can develop a permanent fold when a sheet is bent and then released.

**Method:** We do this by running Experiment 1 to measure how each native bending law responds to loading and unloading, Experiment 2 to compare free release against a plastic reference, and Experiment 3 to check what the full learned solver does to a flexible strip.

# Can NeDO retain a paper crease?

**Finding.** Neither pinned implementation automatically changes a hinge’s preferred angle under load. The published method accommodates plastic bending, but the tested releases require an added material law to reproduce that behavior. A bent shape on screen is insufficient evidence. Even a flat strip moved during the learned solver’s unloaded control.

[Watch the 3D fold and release](results/studio/fold.mp4) · [Original angle trace](results/fold.mp4) · [Experiment source](../../src/plasticity/)

[![Blue NeDO sheet and gold plastic model after release](results/studio/fold.jpg)](results/studio/fold.mp4)

Watch the gold sheet open and settle while the blue sheet continues to move. The blue sheet looks folded, but its shape alone cannot tell us whether the material has acquired a permanent crease.

In the recording, both sheets follow a prescribed 135° fold for one second and remain clamped for 0.25 s. The motion before release illustrates the imposed starting bend. The left simulation starts from that folded geometry at rest and replays measured vertex positions for four seconds. The right uses a separate two-panel calculation with a yielding hinge. Its settled pose is held for the last two seconds. The first view runs at half speed. A side view then replays the first half second after release at one-eighth speed. Look for the rounded bend in blue and the sharp corner in gold. The clip pauses on the last replay frame for one second. The tip angle measures the direction from the crease to the free edge. Flat is 0°.

## Experiment 1 results — Does bending change the preferred angle?

**Purpose.** A permanent crease changes the angle at which the sheet stops pushing back. We can test this directly without gravity, contacts or a gripper.

**Method.** We called the two published code paths on a unit hinge with damping disabled. We swept from flat to 15°, 30°, 45°, 90° and 135° in 1° steps, returning to flat each time. We divided torque by angular stiffness and compared the responses at the same angles on the way up and down.

| Native law | Samples | Largest error against elasticity | Loading vs unloading gap |
|---|---:|---:|---:|
| [Standalone](results/standalone.6v24kbv0/hinge.csv) | 635 | 3.08 × 10⁻⁷ rad | 0 |
| [Newton-Neural](results/newton.ddtg5z47/hinge.csv) | 635 | 4.94 × 10⁻⁷ rad | 0 |

**Interpretation.** Both responses matched elasticity well within the 0.0001 rad test tolerance. The [standalone kernel](../../submodules/nedo/nedo/energy/kernels.py#L53) at 7fdfb8c always favors flat. The [Newton-Neural force path](../../submodules/newton-neural/newton_neural/_src/solvers/solver_nedo.py#L757) at a0099d8 uses a preset rest angle. Its Newton 1.8.0 rest variable remained at zero. This matters because a manually assigned angle could represent a preformed fold, while creating a new fold requires updating material history. [Probe statistics](results/release.k6m3k3z8/probe.json)

## Experiment 2 results — How much fold remains after release?

**Purpose.** A forced return to flat can bend a material in reverse. Free release tests the shape it prefers without applying that extra load.

**Method.** We modeled a 100 × 40 mm strip as two rigid panels of areal density 80 g/m². One panel stayed fixed. The moving panel had inertia 1.33 × 10⁻⁷ kg m² about the fold, hinge stiffness 4 × 10⁻⁵ N m/rad and critical damping. We integrated free rotation with semi-implicit Euler for two seconds using each measured native torque curve and a separate implementation of [NeDO Eq. 16](https://zhoujingyu.com/nedo.pdf#page=17). The plastic control used an illustrative 30° yield angle and hardening coefficient 0.25. We repeated all cases at 300 and 600 Hz with 0.25 and 0.5 s holds.

Each result below is the angle left after release. A reading of 0° means the panels returned to flat.

| Applied bend | Standalone law | Newton-Neural law | Plastic control | Eq. 16 prediction |
|---:|---:|---:|---:|---:|
| 15° | 0° | 0° | 0° | 0° |
| 30° | 0° | 0° | 0° | 0° |
| 45° | 0° | 0° | 12° | 12° |
| 90° | 0° | 0° | 48° | 48° |
| 135° | 0° | 0° | 84° | 84° |

**Interpretation.** All [60 releases](results/release.k6m3k3z8/summary.csv) met the criteria of less than 0.5° final half-second drift, less than 0.01% of peak kinetic energy during that interval and less than 1° error against their theoretical targets. A virgin Eq. 16 hinge retains the bend above yield divided by 1.25. For example, (135° − 30°) / 1.25 gives 84°. This confirms the reference calculation. It does not validate the illustrative parameters against real paper or demonstrate plasticity inside the learned solver.

## Experiment 3 results — Can a flexible sheet look creased without plasticity?

**Purpose.** Check whether visible residual folds provide reliable evidence when the full solver, inertia and many bending edges are active.

**Method.** We ran standalone NeDO on an NVIDIA RTX 6000 Ada using the same size strip with its pretrained network. We rotated the free half about the centerline to define the starting geometry, set initial velocity to zero and left the other half fixed. Each release lasted four seconds without gravity or body contact. The baseline used 5 mm grid spacing, 320 triangles, density 0.08 kg/m², both membrane coefficients 50, edge coefficient 0.001, damping rate 12/s, zero friction, 0.3 mm cloth contact radius and a 1 mm query radius. We sampled at 60 Hz. The local angle uses the first free vertex row. The tip angle uses the last row. Both use positions averaged across the width.

| Initial bend | Grid | Steps/s | Iterations | Local angle at 4 s | Tip angle at 4 s | Tip range in final 0.5 s |
|---:|---:|---:|---:|---:|---:|---:|
| 0° control | 5 mm | 300 | 15 | −40.0° | −63.4° | 39.2° |
| 15° | 5 mm | 300 | 15 | −49.1° | −80.9° | 5.1° |
| 90° | 5 mm | 300 | 15 | 16.7° | 48.7° | 0.11° |
| 135° | 10 mm | 300 | 15 | −33.0° | −48.9° | 3.43° |
| 135° | 5 mm | 300 | 15 | 42.8° | 119.6° | 2.11° |
| 135° | 2.5 mm | 300 | 15 | 28.0° | 134.3° | 5.22° |
| 135° video | 5 mm | 600 | 60 | 46.1° | 122.4° | 3.23° |

**Controls.** A separate flat-start diagnostic recorded 0.131 mm maximum first-step motion and zero displacement of the fixed vertices. With contact stiffness set to zero and the Divide and Truncate safeguard retained, the initially flat tip still reached −76.3°. Perturbing the start by ±0.001° gave −80.4° and −80.1°. Replacing the material with the release defaults reduced flat-start drift to a final 3.67°. Disabling both contact stiffness and the safeguard produced nonfinite or extreme trajectories. Those runs were excluded from quantitative fold comparisons. The specific cause of drift is unresolved.

**Interpretation.** The tip can stay bent, reverse direction or continue moving in this setup. The recorded 122.4° tip angle is a snapshot of an unsettled sheet. The 90° test’s apparent proximity to 48° also cannot establish yielding given the failed flat controls and unchanged rest law. These tests rule out interpreting the strip’s final shape as a measurement of plasticity.

[Main sweep](results/strip.lm5wh75k/summary.csv) · [Flat, mirrored and repeat controls](results/strip.rohuw9jb/summary.csv) · [First-step and safeguard checks](results/drift.44bbwr76/summary.csv) · [Contact and material controls](results/drift.zyrbwlyq/summary.csv)

## Comparison with the paper and decision

[NeDO Fig. 16 and Eq. 16](https://zhoujingyu.com/nedo.pdf#page=17) describe plastic sheet examples and an energy with evolving rest angle and accumulated plastic rotation. The authors do not report a directly comparable unloaded-strip angle. The angles in Experiment 2 are derived from the equation under our assumptions. [Narain et al.](https://graphics.berkeley.edu/papers/Narain-FCA-2013-07/Narain-FCA-2013-07.pdf) also address material weakening and mesh alignment, which affect how sharp a crease looks.

For paper manipulation, add an explicit history-dependent bending law, verify the unloaded flat control and calibrate against physical folds before relying on a simulated crease. The present experiments establish a material capability gap in the tested revisions. They do not establish its cause in other revisions or predict real paper behavior.
