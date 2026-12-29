"""Adapt standalone bending gradients. Example: flat hinge -> zero forces."""

import warp as wp

from nedo.energy.kernels import bending


@wp.kernel
def forces(points: wp.array(dtype=wp.vec3), output: wp.array(dtype=wp.vec3)):
    """Evaluate a unit hinge. Example: planar points -> four zero vectors."""
    # Convert the energy gradient into the internal force.
    energy, gi, gj, gk, gl = bending(
        points[0], points[1], points[2], points[3], 1.0, True, True
    )
    output[0] = -gi
    output[1] = -gj
    output[2] = -gk
    output[3] = -gl
