**Objective:** We want to show how the simulated objects move and connect their motion to the measurements in the [lab report](../../experiments/README.md).

**Method:** We do this by lighting the saved 3D surfaces in Mitsuba, rendering each pose on an NVIDIA RTX 6000 Ada and adding the readings after rendering. The studio fixtures, colors and paper markings are visual aids. They exert no forces.

[Watch all six clips](../../experiments/overview/results/NeDO.mp4)

| Scene | Source and playback |
|---|---|
| Shirt, sheets and ball | The saved performance examples under `performance/results/smoke.qYvShxvA` show the robot at triple speed and the other two examples at normal speed. The ball impact repeats at one-sixth speed. Time and memory come from separate benchmark runs. |
| Slider and pad | The surfaces and force labels interpolate between the recorded states in `coupling/results/drop`. We use zero force before the first step. The video presents 25 ms over six seconds. |
| Paper | The opening bend is prescribed. The blue strip uses the saved NeDO vertices after release. The gold panels follow the separate yielding hinge calculation. A side view replays the first half second after release. Angles describe the tip direction. |
| Beam | Two fresh runs of the striped 100-to-1 beam saved every update. The tip reading tracks the middle point of the free end. Playback runs at quarter speed. The input files and movements are in `convergence/results/studio`. |

Every clip holds its last image for one second. Slow replays interpolate 3D positions between saved samples. They provide no additional solver measurements.

## Reproduce the videos

From the project root on a CUDA GPU with OptiX and DejaVu Sans, use Python 3.12 with the saved experiment data in place.

```sh
python -m pip install -r src/studio/requirements.txt
python src/studio/movies.py
python src/studio/reel.py
```

For a single clip, run `python src/studio/movies.py fold`. This writes `fold.mp4` and `fold.jpg` to `experiments/plasticity/results/studio`. The other choices are `shirt`, `sheets`, `ball`, `contact` and `beam`.
