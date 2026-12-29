**Objective:** We want to decide whether NeDO can support a simulated robot hand that touches, deforms and releases an object while responding to the force it feels.

**Method:** We do this by running Experiment 1 to measure how fast objects move in simulation, Experiment 2 to test whether the object pushes back on a robot controlled by MuJoCo, Experiment 3 to test whether a sheet remembers a fold, and Experiment 4 to check whether the computed deformation is accurate as the material gets stiffer and the mesh gets finer.

# NeDO for robot manipulation | Laboratory findings

**Recommendation.** Use the tested software for demonstrations of cloth moving around a prescribed robot path. Before relying on it to train a robot to control grip force, connect the measured reaction to the robot and validate the resulting motion. Before treating a visible fold as a permanent crease, verify that the material has changed its preferred shape.

[Watch all six simulations in one video](overview/results/NeDO.mp4) · [How the recordings were made](../src/studio/README.md)

## Experiment 1 results — Can the computer keep up?

We timed a robot folding a shirt, five sheets settling on a rotating sphere, and a soft ball hitting the floor. On an NVIDIA RTX 6000 Ada, the computer needed **0.20, 0.81 and 2.18 seconds**, respectively, to calculate one second of motion. The three scenes used up to 746, 914 and 2,572 MiB of GPU memory.

The shirt left substantial time for other robot calculations. The sheets briefly fell behind in every trial. The ball missed every measured deadline. The original paper reached the same conclusion about average speed for these examples. Different hardware and solver settings limit direct comparisons. [Experiment 1 report and paper comparison](performance/README.md)

[Robot folding a shirt](performance/results/studio/shirt.mp4) · [Five sheets](performance/results/studio/sheets.mp4) · [Ball impact and slow replay](performance/results/studio/ball.mp4)

## Experiment 2 results — Does the object push back?

A 100 g slider fell toward a soft pad. If the pad pushed back on the slider, it should have fallen more slowly than an identical slider in empty space. NeDO reported an upward force that reached **16.02 N**, but MuJoCo received **0 N** from the pad through the tested direct connection. Both sliders fell 3.27 mm in 25 milliseconds.

When we explicitly applied an upward force equal to the slider’s weight, it stayed still. When we replayed one measured contact force for a single update, the slider slowed by the predicted 0.019 m/s. The robot solver can respond to a supplied force. The missing step is getting the pad’s reaction into that input automatically. A demonstration showing a pad compressing therefore cannot establish that the robot feels it.

[Watch the slider and force measurements](coupling/results/studio/contact.mp4) · [Experiment 2 evidence, code and integration scope](coupling/README.md)

## Experiment 3 results — Does a sheet remember a fold?

We folded a simplified hinge to 90° and removed the load. The bending laws taken from both released implementations returned the hinge to **0°**. A separate implementation of the paper’s plasticity equation retained **48°** with the chosen test parameters.

A permanent crease changes the angle at which the material naturally rests. A full simulated sheet can stay bent for other reasons. Even an initially flat control moved in the full solver, so we cannot use its final angle as evidence of plasticity. The 48° result demonstrates the added equation. It does not predict the crease angle of real paper.

The recording uses a deeper **135°** fold. The blue sheet shows how NeDO calculated the motion after the clamp let go. The orange hinge uses the added plasticity equation and retains **84°**. These are different models of the same imposed bend.

[Watch the fold and release](plasticity/results/studio/fold.mp4) · [Experiment 3 material tests](plasticity/README.md)

## Experiment 4 results — How fine does the mesh need to be?

**For the beam we tested, start with 12.5 mm cells.** That means dividing the beam into four cells across its 50 mm thickness. With 960 updates per second and 240 rounds of calculation per update, the predicted tip position stayed within **0.50 mm** of an independent calculation. Our target was 1 mm over the first tenth of a second.

We held one end of a 400 mm beam fixed and let the other end bend under its own weight. The beam had a uniform stiffness of 1 MPa. Here’s what happened when we changed the size of the pieces that make up the simulated beam, called the mesh.

| Cell width | Largest error in tip position | Did it meet the 1 mm target? |
|---|---:|---|
| 25 mm | 3.10 mm | No |
| **12.5 mm** | **0.50 mm** | **Yes, with the fewest cells** |
| 8.33 mm | 0.16 mm | Yes, with the smallest error |
| 6.25 mm | 0.57 mm | Yes, but accuracy got worse |

**Why did the finest mesh do worse?** More pieces give NeDO more equations to solve. If it moves on to the next instant too soon, its prediction can still be changing. This is why increasing mesh detail alone can make the answer less accurate.

**When did NeDO become unreliable?** At the original settings of 120 updates per second and 15 rounds per update, we saw two different problems.

- **The beam bent far too much.** For a very stiff beam, the reference predicted a drop of 0.094 mm. NeDO predicted 17.45 mm in the first run, about 186 times as much. The simulation kept running.
- **Parts of the beam turned inside out.** When alternating sections were 425 times as stiff as their neighbors, the mesh became physically invalid in all three trials. At 400 times the stiffness, this happened in one of three trials.

**What this means for a robot hand.** The 12.5 mm result applies to this beam. We found no universal maximum mesh size. Before trusting a fingertip simulation, repeat the accuracy check with the fingertip’s shape, material and contact forces.

[Read the convergence report](convergence/README.md) · [Watch the same beam bend with 15 and 400 rounds per update](convergence/results/studio/beam.mp4)

## What would justify the next decision?

The most direct next test is to feed the pad reaction into the slider exactly once per update. Check that the slider slows after contact, that the pad supports its weight at rest and that smaller time steps give similar results. Only then can the team evaluate whether the feedback is accurate and stable enough for robot control.
