# Sharpa fingertip simulation in Newton

[Project page](https://tactilesim.github.io/) · Jessica Yin and Lei Su, leads · Reviewed 2026-12-28

## Contact model

Sharpa images elastomer deformation. Newton finds the surface where object and pad pressures balance. Integrating pressure gives the contact force. Each of 57,600 sensing sites (taxels) per fingertip measures distance inward from the resting pad along its normal to that surface. This shared construction lets agents check force and contact location against the map.

## Calibration and implementation

The team used over 30,000 indentations across different shapes. Manufacturing consistency underpins reuse across hands. For the [frozen pad assets](https://github.com/newton-physics/newton-assets/tree/main/flexiv_rizon4s_sharpa_wave/pads), they sample linear hydroelastic stiffness log-uniformly during training.

| Pad | Range (Pa/m) |
|---|---|
| Fingers | 2.4e8–2.7e9 |
| Thumb | 2.6e8–4.0e9 |

The [Newton example](https://github.com/newton-physics/newton/blob/main/newton/examples/sensors/example_sensor_tactile.py) uses SensorTactile. Check pad selection, pad-local positions in meters and outward normals. The article describes deformation in millimeters. Verify API units before conversion.

## Evidence from LEGO insertion

Figures 6–7 report 85–87% simulated success across inputs. Real success over 20 trials per condition varied sharply.

| Tactile input | Fully seated |
|---|---:|
| Continuous deformation | 80% |
| Contact point and force | 55% |
| Binary map | 30% |
| None | 5% |

The policy also used wrist vision and proprioception. Treat these as task-specific results with small samples.
