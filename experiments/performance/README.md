**Objective:** We want to determine whether NeDO can calculate the motion of cloth and soft solids fast enough for a robot simulation to keep pace with the physical world, and how much GPU memory each task requires.

**Method:** We do this by running Experiment 1 to measure the cost of folding a shirt with a robot, Experiment 2 to see whether several interacting layers of cloth cause delays, and Experiment 3 to measure how fast a soft solid deforms on impact. We repeat each scene five times on one NVIDIA RTX 6000 Ada and compare our measurements with the original paper.

# NeDO performance in three manipulation scenarios

**Main finding.** Shirt folding left the most time for other robot calculations. The layered cloth kept pace on average, but briefly fell behind in every trial. The soft ball took more than twice the available time. For a project that requires a robot to squeeze a solid object in real time, the ball is the most relevant warning. A fast shirt simulation does not establish that a soft fingertip or object will be fast enough.

The videos replay saved movement from the same three scenarios. The numbers below each scene come from the five benchmark runs. Playback speed is a viewing choice. We excluded the cost of making these videos from the measurements.

## How to read the results

If the robot moves for one second, the computer has one second to calculate the object's response. A bar extending past the dashed line means the simulation fell behind on average.

![The shirt and sheets finish within one second. The ball takes 2.18 seconds.](results/task1.qaacs5jk/pace.svg)

| Experiment | Computer time for 1 second of motion | Did it keep up? | Peak GPU memory |
|---|---:|---|---:|
| 1. Robot folding a shirt | 0.20 s | Yes, in every measured interval | 746 MiB |
| 2. Five sheets on a sphere | 0.81 s | Usually, with one delay per trial | 914 MiB |
| 3. Soft ball hitting the floor | 2.18 s | Missed every measured deadline | 2,572 MiB |

The time column measures sustained computation after startup. The memory column includes startup because the GPU needs enough space to begin the simulation. MiB is a unit of storage. The largest value here is about 2.51 GiB.

## Experiment 1 results — Can a robot fold a shirt in real time?

[Watch the gripper lift the shirt at 3× speed](results/studio/shirt.mp4)

[![Watch the gripper lift the shirt at 3× speed](results/studio/shirt.jpg)](results/studio/shirt.mp4)

**Why we ran it.** A robot manipulating cloth needs to predict how the fabric moves as the gripper changes position. We wanted a baseline for the cost of calculating that motion.

**Procedure.** A simulated Franka robot followed a recorded path while NeDO calculated how a T-shirt bent, stretched and folded around the gripper. The shirt contained 6,436 moving points. The robot repeated the same motion in each trial.

**Result.** The computer took 0.20 seconds to calculate one second of motion. All 1,680 measured intervals finished on time. The slowest took 27.3 milliseconds to calculate 100 milliseconds of shirt motion. [View the timing trace](results/task1.qaacs5jk/franka/1/speed.svg)

**Interpretation.** On average, about 0.80 seconds per second remained for other calculations. This makes the shirt a practical starting point for a real-time demonstration. The robot followed a fixed path, so we did not test whether it could feel resistance from the shirt or adjust its grip.

## Experiment 2 results — Can several layers of cloth cause a delay?

[Watch the layers slide over each other at normal speed](results/studio/sheets.mp4)

[![Watch the layers slide over each other at normal speed](results/studio/sheets.jpg)](results/studio/sheets.mp4)

**Why we ran it.** A robot controller waiting for a prediction can miss a deadline even when the average simulation speed looks fast. We wanted to see whether multiple fabric contacts produced brief delays.

**Procedure.** Five sheets containing 13,005 moving points settled onto a sphere for two seconds. The sphere rotated for two seconds and then stopped for two seconds. NeDO calculated contact between the layers and with the sphere.

**Result.** A second of motion cost 0.81 seconds on average. Five of 290 intervals missed the deadline. The delay occurred in every trial at the same point, between 0.30 and 0.40 seconds as the sheets settled. The slowest interval required 106 milliseconds for 100 milliseconds of motion. [View the timing trace](results/task1.qaacs5jk/sphere/1/speed.svg)

**Interpretation.** The simulation could catch up later. A controller that needed an answer at the end of that interval would still have waited up to 6 milliseconds longer than planned. Before using this workload for control, measure it at the actual controller update rate.

## Experiment 3 results — Can a soft solid deform in real time?

[Watch the drop and a close-up of the first impact at one-sixth speed](results/studio/ball.mp4)

[![Watch the drop and a close-up of the first impact at one-sixth speed](results/studio/ball.jpg)](results/studio/ball.mp4)

**Why we ran it.** A soft fingertip or foam object deforms throughout its interior. We used a ball to test a case where the solver must calculate that internal deformation as well as surface contact.

**Procedure.** We released a 30 cm ball with its lowest point 50 cm above the floor. NeDO calculated the fall, compression and rebound using 76,309 points connected into 180,988 small solid elements called tetrahedra.

**Result.** One second of motion cost 2.18 seconds. All 190 measured intervals fell behind. The slowest interval, around first impact, needed 703 milliseconds for 100 milliseconds of motion. The ball used up to 2,572 MiB during warm-up and 1,632 MiB during timed motion. [View timing](results/task1.qaacs5jk/squishy-ball/4/speed.svg) · [View memory](results/task1.qaacs5jk/squishy-ball/2/memory.svg)

**Interpretation.** Even with no robot controller or graphics running, this configuration would need about 2.18 times its measured throughput to keep up on average. Reducing the number of elements could help, but doing so may change how much the ball compresses. The [mesh study](../convergence/README.md) explains how to check that tradeoff. The ball is a demanding example, not a calibrated fingertip.

## Comparison with the published study

[Zhou and colleagues, Table 4](https://zhoujingyu.com/nedo.pdf#page=18) used an RTX 4090. Both studies advance motion in 300 updates per simulated second. Each update must average **3.33 milliseconds or less** to keep up. For example, the layered cloth took 2.69 milliseconds per update, so 300 updates took 807 milliseconds.

| Scene | Our mean time per update, median of 5 trials | Range of our trial means | Paper mean | Difference from paper |
|---|---:|---:|---:|---:|
| Shirt | 0.667 ms | 0.658–0.674 ms | 1.49 ms | 55.3% less time |
| Five sheets | 2.690 ms | 2.655–2.750 ms | 2.99 ms | 10.0% less time |
| Ball | 7.273 ms | 7.221–7.301 ms | 28.00 ms | 74.0% less time |

**Both studies reach the same conclusion about real time.** The cloth cases met the average budget and the ball exceeded it. The numerical differences cannot be attributed to the GPU alone. The shirt used an 8 mm contact radius here versus 5 mm in the paper. The sheets used a 20 mm search radius versus 12 mm. The ball used 15 refinements per update and a 5 mm search radius versus 15–30 refinements and 3.5 mm. The paper gives no comparable memory measurements for these scenes. Its maximum individual update times cannot be compared directly with our 30-update averages.

## Reliability check — Did the same motion produce the same result?

Timing varied little across five repeats. **The final shapes varied considerably.** To check whether our timing code explained the differences, we ran the authors’ unmodified program three times per scene. We compared the positions of matching points on the objects after 60 updates, 120 updates and at the end.

| Scene | Final differences between original runs | Final differences between timed runs | Original versus timed runs |
|---|---:|---:|---:|
| Shirt | 21–143 mm | 17–128 mm | 19–143 mm |
| Five sheets | 72–83 mm | 63–89 mm | 62–90 mm |
| Ball | 11.5–13.2 mm | 9.6–22.4 mm | 7.4–19.9 mm |

Each range summarizes the root-mean-square distance between matching points for every pair of runs in that group. Larger values mean greater disagreement. Even two runs of the original shirt example could differ by roughly 14 cm on this measure. We can estimate runtime for these scenes, but we cannot promise a repeatable fold or identify which run best matches reality. No physical measurements were used.

## Measurement details and supporting data

We ran one scene at a time, rotated the order, and started each trial in a fresh process. We used standalone NeDO revision `7fdfb8c` and the released pretrained weights identified by the input hashes in the [trial manifest](results/task1.qaacs5jk/franka/1/inputs.json). The solver refined each update five times for the shirt and fifteen times for the other scenes.

We excluded the first 60 updates from the speed calculation. We waited for the GPU before and after every 30 updates, equivalent to 100 ms of motion. The timer covered control inputs, collision handling, neural inference and motion updates. Graphics, file writes, validation, tactile sensing and MuJoCo were outside the measurement. Individual updates can be slower than their interval average.

We sampled the process’s GPU memory about every 10.7 ms. The longest gap was 153 ms, so brief peaks may be higher. Allow extra space when sizing a system. Planning from the ball’s sustained memory alone would miss 940 MiB used during startup.

- [All trial results, effective frame rates and 30 plots](results/task1.qaacs5jk/report.md)
- [Repeated-run comparisons and interval counts](results/task1.qaacs5jk/review.json)
- [Original runs](results/smoke.qYvShxvA/) · [First repeat](results/task1.qaacs5jk/stock_repeat_1/) · [Second repeat](results/task1.qaacs5jk/stock_repeat_2/)
- [Benchmark source](../../src/performance/) · [Execution instructions](../../documentation/)
