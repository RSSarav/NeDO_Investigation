**Objective:** We want to measure the speed and memory required for each scene.

**Method:** We do this by running Experiment 1 to time a shirt fold, Experiment 2 to measure delays during layered contact and Experiment 3 to measure a solid ball impact. Each scene has five scheduled trials.

# Standalone NeDO measurements

GPU — NVIDIA RTX 6000 Ada Generation

Read the [experiment summary](../../README.md) for interpretation. A real-time factor (RTF) of 1 means the simulation keeps pace. Effective FPS counts 60 Hz intervals of motion computed per second.
Each window covers 100 ms of motion. P95 is the cost that 95% of windows met or beat within a trial. We report medians across trials.
VRAM columns show the largest sampled values across completed trials.

|Scene|Complete|ms/step (range)|P95 ms|Steps/s|RTF|60 Hz FPS|Process MiB|Timed MiB|
|---|---|---|---|---|---|---|---|---|
|franka|5/5|0.667 (0.658–0.674)|0.72|1499.80|5.00|299.96|746.0|746.0|
|sphere|5/5|2.690 (2.655–2.750)|3.17|371.75|1.24|74.35|914.0|856.0|
|squishy-ball|5/5|7.273 (7.221–7.301)|10.54|137.50|0.46|27.50|2572.0|1632.0|

## Comparison with [NeDO Table 4](https://zhoujingyu.com/nedo.pdf#page=18)

The authors used an RTX 4090. See the [experiment notes](../../README.md) for configuration differences. Table 4 gives no VRAM baseline.
A negative time difference means fewer milliseconds per step. Incomplete series are excluded from this comparison.

|Scene|Measured ms|Paper ms|Time difference|Measured FPS|Paper FPS|Real-time pace|
|---|---|---|---|---|---|---|
|franka|0.667|1.49|-55.3%|299.96|134.04|Meets average budget|
|sphere|2.690|2.99|-10.0%|74.35|66.81|Meets average budget|
|squishy-ball|7.273|28.00|-74.0%|27.50|7.14|Below real time|

## Trial records

- [franka/1/status.json](franka/1/status.json) · largest vertex difference from reference 69.94 mm · 0.0% of windows behind real time · peak above context 320.0 MiB · [speed](franka/1/speed.svg) · [VRAM](franka/1/memory.svg)
- [franka/2/status.json](franka/2/status.json) · largest vertex difference from reference 144 mm · 0.0% of windows behind real time · peak above context 320.0 MiB · [speed](franka/2/speed.svg) · [VRAM](franka/2/memory.svg)
- [franka/3/status.json](franka/3/status.json) · largest vertex difference from reference 151 mm · 0.0% of windows behind real time · peak above context 320.0 MiB · [speed](franka/3/speed.svg) · [VRAM](franka/3/memory.svg)
- [franka/4/status.json](franka/4/status.json) · largest vertex difference from reference 80.59 mm · 0.0% of windows behind real time · peak above context 320.0 MiB · [speed](franka/4/speed.svg) · [VRAM](franka/4/memory.svg)
- [franka/5/status.json](franka/5/status.json) · largest vertex difference from reference 395.1 mm · 0.0% of windows behind real time · peak above context 320.0 MiB · [speed](franka/5/speed.svg) · [VRAM](franka/5/memory.svg)
- [sphere/1/status.json](sphere/1/status.json) · largest vertex difference from reference 494 mm · 1.7% of windows behind real time · peak above context 488.0 MiB · [speed](sphere/1/speed.svg) · [VRAM](sphere/1/memory.svg)
- [sphere/2/status.json](sphere/2/status.json) · largest vertex difference from reference 491.2 mm · 1.7% of windows behind real time · peak above context 488.0 MiB · [speed](sphere/2/speed.svg) · [VRAM](sphere/2/memory.svg)
- [sphere/3/status.json](sphere/3/status.json) · largest vertex difference from reference 348.4 mm · 1.7% of windows behind real time · peak above context 488.0 MiB · [speed](sphere/3/speed.svg) · [VRAM](sphere/3/memory.svg)
- [sphere/4/status.json](sphere/4/status.json) · largest vertex difference from reference 339.1 mm · 1.7% of windows behind real time · peak above context 488.0 MiB · [speed](sphere/4/speed.svg) · [VRAM](sphere/4/memory.svg)
- [sphere/5/status.json](sphere/5/status.json) · largest vertex difference from reference 411.3 mm · 1.7% of windows behind real time · peak above context 488.0 MiB · [speed](sphere/5/speed.svg) · [VRAM](sphere/5/memory.svg)
- [squishy-ball/1/status.json](squishy-ball/1/status.json) · largest vertex difference from reference 58.77 mm · 100.0% of windows behind real time · peak above context 2124.0 MiB · [speed](squishy-ball/1/speed.svg) · [VRAM](squishy-ball/1/memory.svg)
- [squishy-ball/2/status.json](squishy-ball/2/status.json) · largest vertex difference from reference 67.02 mm · 100.0% of windows behind real time · peak above context 2146.0 MiB · [speed](squishy-ball/2/speed.svg) · [VRAM](squishy-ball/2/memory.svg)
- [squishy-ball/3/status.json](squishy-ball/3/status.json) · largest vertex difference from reference 62.62 mm · 100.0% of windows behind real time · peak above context 2124.0 MiB · [speed](squishy-ball/3/speed.svg) · [VRAM](squishy-ball/3/memory.svg)
- [squishy-ball/4/status.json](squishy-ball/4/status.json) · largest vertex difference from reference 57.06 mm · 100.0% of windows behind real time · peak above context 2126.0 MiB · [speed](squishy-ball/4/speed.svg) · [VRAM](squishy-ball/4/memory.svg)
- [squishy-ball/5/status.json](squishy-ball/5/status.json) · largest vertex difference from reference 58.42 mm · 100.0% of windows behind real time · peak above context 2124.0 MiB · [speed](squishy-ball/5/speed.svg) · [VRAM](squishy-ball/5/memory.svg)
