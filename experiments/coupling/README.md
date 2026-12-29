**Objective:** We want to know whether a MuJoCo-controlled body automatically feels the reaction when it compresses a NeDO pad.

**Method:** We do this by running Experiment 1 to establish how a 100 g slider moves under gravity and a known force, Experiment 2 to measure what NeDO reports during impact, and Experiment 3 to check whether Newton passes that load to MuJoCo through shared state.

**Result.** The slider fell **3.270 mm** in 25 ms, exactly as far as in free fall. The pad center moved **1.967 mm** and NeDO reported **16.024 N** of upward force at the final step. MuJoCo received **0 N** from the pad. The pinned external rigid mode therefore needs an explicit return path. A sensor reading alone cannot make a robot feel resistance.

[Watch the 3D impact](results/studio/contact.mp4) · [Original cross-section and force plots](results/drop/contact.mp4) · [Recorded steps](results/drop/steps.csv)

[![Metal slider compressing the green pad with force readings from each program](results/studio/contact.jpg)](results/studio/contact.mp4)

Watch the two numbers as the block sinks into the green pad. The force measured by the pad rises while the force passed to MuJoCo stays at zero. The video stretches 25 milliseconds into six seconds, then pauses for one second. We filled the gaps between 16 saved positions by moving each point along a straight line. The surface connects the [recorded pad points](results/drop/geometry.npz). Contact begins up to 1 mm outside those points, which explains the small visible gap.

## Experiment 1 results — Can we stop the block ourselves?

We needed to rule out a simple explanation for the falling block. What if MuJoCo ignored even a force we sent directly?

First we dropped the block without the pad. It fell **3.27 mm**. Then we repeated the drop and applied just enough upward force to balance its weight. **The block stayed still.**

This gives us a baseline. MuJoCo can respond when a force reaches it. We can now check whether the pad sends that force automatically and whether the block falls less than 3.27 mm.

## Experiment 2 results — Can the pad report a reaction?

We passed the slider pose and velocity from MuJoCo to NeDO after each step. NeDO first reported upward contact at step 9 (15 ms). The force grew from 1.142 N to 16.024 N by step 15. The slider still ended at −0.24525 m/s, matching free fall at every recorded position. The force inferred independently from its motion was effectively zero, using mass × (velocity change / timestep + 9.81).

This caller deliberately transfers motion only. By itself that result says what happens when the application omits feedback. Experiment 3 tests whether the built-in adapter supplies the missing transfer.

## Experiment 3 results — Does sharing Newton state transfer the load?

We used Newton's `SolverMuJoCo(use_mujoco_cpu=True)` and `SolverNeDO` on one model, sharing the same input and output states. The caller advanced MuJoCo first and NeDO second, then swapped the two states. It neither cleared nor overwrote either force buffer during the baseline.

| Observation | Shared states | One recorded pulse |
|---|---:|---:|
| Upward load supplied at step 10 | 0 N | 1.136518 N |
| Step 10 upward load inferred from velocity | ≈0 N | 1.136517 N |
| Downward speed after step 10 | 0.16350 m/s | 0.14456 m/s |
| Total travel in 25 ms | 3.270 mm | 3.081 mm |

The [shared-state trace](results/drop/shared.csv) shows both force buffers stayed zero through all 15 steps, including six subsequent steps after the first contact load. The largest inferred non-gravity force was below 0.00000007 N. The shared run reached 16.024 N of exported force. Its first positive export differed slightly from the separate-model run, so we used the shared run's own step 9 sample for the control.

For the [pulse control](results/drop/pulse.csv), we applied that one sample to `body_f` at step 10. The predicted change in velocity was 1.136518 / (600 × 0.1) = 0.01894 m/s, matching the observed difference. This verifies the receiving path for a single known input. It does not establish closed-loop stability or validate the physical magnitude of the exported force.

## Why the reaction does not reach MuJoCo automatically

The [solver](../../submodules/newton-neural/newton_neural/_src/solvers/solver_nedo.py) disables its own rigid optimizer in external mode. In the contact launch (lines 1004–1022), that disables the body write in the [kernel](../../submodules/newton-neural/newton_neural/_src/nedo/kernels.py) at lines 803–806. These excerpts show the relevant control flow.

```python
# SolverNeDO._evaluate_contact_forces
integrate = self.rigid_optimizer is not None
# The launch passes int(integrate) as write_body, zero in external mode.

# accumulate_body_particle_contact_force
if write_body == 1 and body_index >= 0:
    wp.atomic_add(body_forces, body_index, -force)
    wp.atomic_add(body_torques, body_index, wp.cross(lever, -force))

# Separate export_body_particle_contact_force kernel, lines 870–872
# With active contact it can still report the reaction in CONTACT_F.
if active:
    wrench = wp.spatial_vector(-force, wp.cross(lever, -force))
contact_f[i] = wrench
```

The difference is visible in the input that Newton passes to MuJoCo. Below is the relevant excerpt from the installed Newton 1.8.0 `solver_mujoco.py`, around line 6184. Ellipses mark omitted arguments.

```python
# The MuJoCo adapter takes its load from state.body_f.
wp.launch(
    apply_mjc_body_f_kernel,
    dim=(nworld, nbody),
    inputs=[
        self.mjc_body_to_newton,
        model.body_flags,
        state.body_f,
        ...,
    ],
    outputs=[xfrc],
)
```

Think of `contact_f` as the force gauge and `body_f` as the force applied to the robot. The gauge can register a load while the robot receives none. The export writes a diagnostic array. The Newton MuJoCo adapter consumes `state.body_f`. These arrays are distinct. Neither sharing the states nor requesting the diagnostic transfers its contents. NeDO's internal rigid optimizer is a different mode. We did not test Newton proxy coupling, ADMM, MuJoCo Warp stepping or other revisions.

## How difficult is automatic feedback?

These are engineering estimates for one developer familiar with Newton. They are separate from measured results. No upstream implementation was modified.

| Scope | Estimated effort | What must work |
|---|---|---|
| Single-body adapter outside the submodule | 1–2 days | Accumulate active soft rows after the rigid-row capacity offset. Apply the resulting force on the next step. Check sign, force units, reset behavior and no-contact frames. |
| Reusable external-mode bridge | 3–5 additional days | Map shapes to moving bodies on device, accumulate six-component wrenches, preserve unrelated loads, handle batching and overflow, and prevent duplicate application. Add regression tests and an opt-in API if upstream integration is desired. |
| Stable coupling over a range of stiffnesses and masses | 1–3 additional weeks, with significant uncertainty | Compare delays, substeps and relaxed iterations against an independent reference. Restore state, history and contact caches before repeating a step. Validate energy, impulse, indentation, drift and failure boundaries. |

**Recommended design.** Start outside the submodule. For a permanent submodule change, add an optional force-collection hook after the final contact export in `solver_nedo.py`. In `kernels.py`, sum each active contact into a dedicated per-body buffer. The caller should combine that buffer with existing loads once before the next MuJoCo step, then clear only the coupling contribution. Leave the default behavior unchanged. Test that forces return to zero when contact ends and that an off-center press produces the correct torque. The existing contact export already gives the world-frame force on the contacted body and torque about its center of mass. Avoid a second sign reversal or a second lever arm. Simply enabling the internal body write would populate optimizer buffers without transferring them to MuJoCo. A callback or wrapper must own the timing and carry the reaction across the state swap. A delayed transfer can destabilize stiff contact, especially when the rigid body is light.

The [NeDO paper](https://zhoujingyu.com/nedo.pdf#page=18) reports a prescribed Franka manipulation case and solver timings. It gives no matching MuJoCo feedback or slider impulse baseline. The control values above come from gravity and momentum balance. [Shinar et al.](https://diglib.eg.org/items/54af7e32-56a8-42f0-be42-4b5363f5f232) explain why the integration scheme matters for coupled rigid and deformable bodies.

## Reproduction details

NeDO ran on an NVIDIA RTX 6000 Ada. The run used Newton-Neural `a0099d8`, Newton 1.8.0, native MuJoCo 3.17.0 and Warp 1.19.0. NeDO ran in FP32 with 20 iterations per step. Each run used 15 steps of 1/600 s. The 20 × 20 mm slider face began 1 mm above the contact band. The fixed-base 40 × 40 × 10 mm pad contained 2,646 nodes at 2 mm spacing, density 1,000 kg/m³, nominal Young's modulus 100 kPa and Poisson ratio 0.35. Contact stiffness was set to 1,000 with zero friction and damping. During adapter setup MuJoCo Warp warned about zero rigid friction. The rigid scene had no second rigid collider and all recorded values were finite.

From the project root, use a fresh output directory, one available GPU and the locked Newton-Neural environment for the first three commands. Use the video environment with Pillow, NumPy and imageio-ffmpeg for the last command.

```bash
export PYTHONPATH="$PWD/submodules/newton-neural"
out=$(mktemp -d experiments/coupling/results/repeat.XXXXXXXX)
python -m doctest src/coupling/feedback.py
python src/coupling/drop.py "$out"
python src/coupling/shared.py "$out"
python src/coupling/replay.py "$out"
```
