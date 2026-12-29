"""Analyze a free slider on a pad in SI units.

Example:
    A 1 kg slider gaining 1 m/s in 0.1 s without gravity needs 10 N.
    inferred_force(1, 0, 1, 0.1, 0) returns 10.0.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Sample:
    """One accepted vertical slider step. Positive is upward.

    Example:
        Sample(0, 0, 9.81, 9.81) records static support of a 1 kg mass.
    """

    before_m_s: float
    after_m_s: float
    exported_n: float
    applied_n: float


def inferred_force(mass: float, before: float, after: float,
                   dt: float, gravity: float = -9.81) -> float:
    """Infer mean non-gravity force for an undamped frictionless slider.

    Args:
        mass: Slider mass in kg.
        before: Initial velocity in m/s.
        after: Final velocity in m/s.
        dt: Positive step duration in seconds.
        gravity: Signed gravitational acceleration in m/s².

    Returns:
        Force on the slider in newtons.

    Raises:
        ValueError: If values are nonfinite or mass or duration is nonpositive.

    Example:
        >>> inferred_force(1, 0, 1, 0.1, 0)
        10.0
    """
    # Reject invalid steps before taking a finite difference.
    if not all(map(math.isfinite, (mass, before, after, dt, gravity))):
        raise ValueError("Nonfinite slider input")
    if mass <= 0 or dt <= 0:
        raise ValueError("Expected positive mass and timestep")
    return mass * ((after - before) / dt - gravity)


def residuals(step: Sample, expected_n: float, mass: float,
              dt: float, gravity: float = -9.81) -> tuple[float, float]:
    """Separate exchange error from rigid response error.

    Args:
        step: Observed slider step with recorded applied interface force.
        expected_n: Export scheduled for this step, accounting for coupling lag.
        mass: Slider mass in kg.
        dt: Step duration in seconds.
        gravity: Signed gravitational acceleration in m/s².

    Returns:
        Applied minus scheduled force and inferred minus applied force, in N.

    Raises:
        ValueError: If the measurements or step parameters are invalid.

    Example:
        >>> residuals(Sample(0, 0, 9.81, 9.81), 9.81, 1, 0.01)
        (0.0, 0.0)
        >>> residuals(Sample(0, -1, 8, 0), 8, 1, 0.1, -10)
        (-8, 0.0)
    """
    # A delayed exchange must be compared to the previous accepted export.
    if not all(map(math.isfinite, (step.exported_n, step.applied_n, expected_n))):
        raise ValueError("Nonfinite interface load")
    observed = inferred_force(mass, step.before_m_s, step.after_m_s, dt, gravity)
    return step.applied_n - expected_n, observed - step.applied_n
