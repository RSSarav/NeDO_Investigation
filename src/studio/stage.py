"""Ray-traced tabletop renderer. Example: stage.render(0) returns a PIL still."""

import numpy as np
from PIL import Image
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")
import drjit as dr

T = mi.ScalarTransform4f


def rgb(value):
    """Specify linear RGB. Example: [1, 1, 1] gives white."""
    return dict(type="rgb", value=list(value))


def finish(color, rough=0.42, metal=0):
    """Set a two-sided finish. Example: rough=.2 gives tighter reflections."""
    # The source cloth is a single surface, visible from either side.
    return mi.load_dict(
        dict(
            type="twosided",
            material=dict(
                type="principled",
                base_color=color if isinstance(color, dict) else rgb(color),
                roughness=rough,
                metallic=metal,
                specular=0.36,
            ),
        )
    )


def light(point, target, size, power):
    """Build a studio softbox. Example: size=1 gives a two-unit half-lit panel."""
    pose = T.look_at(origin=point, target=target, up=[0, 0, 1])
    return dict(
        type="rectangle",
        to_world=pose @ T.scale([size, size, 1]),
        emitter=dict(type="area", radiance=rgb(power)),
    )


def surface(name, points, faces, material, smooth, uv):
    """Upload a triangular surface. Example: three points, one face -> one triangle."""
    mesh = mi.Mesh(
        name,
        len(points),
        len(faces),
        has_vertex_normals=smooth,
        has_vertex_texcoords=uv is not None,
    )
    mesh.set_bsdf(material)
    params = mi.traverse(mesh)
    params["faces"] = np.asarray(faces, np.uint32).ravel()
    if uv is not None:
        params["vertex_texcoords"] = np.asarray(uv, np.float32).ravel()
    params["vertex_positions"] = np.asarray(points, np.float32).ravel()
    params.update()
    return mesh


class Stage:
    """Track animated mesh vertices. Example: Stage(640, 1) previews a scene."""

    def __init__(self, width, spp):
        """Set the film size. Example: width 1920 produces 1080 lines."""
        self.width, self.height = width, width * 9 // 16
        self.spp = spp
        self.parts = []
        self.objects = dict(
            type="scene",
            integrator=dict(type="path", max_depth=3, hide_emitters=True),
        )
        self.denoise = mi.OptixDenoiser((width, self.height))

    def camera(self, center, direction, span, floor, base=(0.35, 0.38, 0.42)):
        """Light a Y-up scene. Example: span=1 frames one unit vertically."""
        self.center = np.array(center)
        self.scale = 1 / span
        view = np.array(direction) / np.linalg.norm(direction)
        # Normalize lengths to keep ray offsets consistent across small specimens.
        camera = T.look_at(origin=view * 4, target=[0, 0, 0], up=[0, 1, 0])
        self.objects.update(
            camera=dict(
                type="perspective",
                fov_axis="y",
                fov=14.25,
                to_world=camera,
                film=dict(
                    type="hdrfilm",
                    width=self.width,
                    height=self.height,
                    rfilter=dict(type="box"),
                ),
            ),
            fill=dict(type="constant", radiance=rgb([0.24, 0.28, 0.35])),
            key=light([-1.45, 2.5, 1.35], [0, 0, 0], 0.98, [7.3, 6.85, 6.4]),
            rim=light([1.2, 1.8, -1.8], [0, 0, 0], 0.95, [3.6, 4.2, 5.0]),
        )
        y = (floor - center[1]) / span
        self.objects["base"] = dict(
            type="rectangle",
            to_world=T.translate([0, y, 0])
            @ T.rotate([1, 0, 0], -90)
            @ T.scale(50),
            bsdf=finish(base, 0.55),
        )

    def add(
        self, xyz, faces, color, rough=0.42, metal=0.0, smooth=True, uv=None
    ):
        """Register static or moving geometry. Example: (10,N,3) gives ten poses."""
        name = f"part{len(self.parts)}"
        points = xyz[0] if xyz.ndim == 3 else xyz
        # Keep source topology and scale fixed for every pose.
        self.objects[name] = surface(
            name,
            (points - self.center) * self.scale,
            faces,
            finish(color, rough, metal),
            smooth,
            uv,
        )
        self.parts.append((name, xyz))

    def build(self):
        """Prepare acceleration structures. Example: build() enables render(0)."""
        self.scene = mi.load_dict(self.objects)
        self.params = mi.traverse(self.scene)

    def render(self, frame):
        """Render an interpolated pose. Example: 1.5 bisects two adjacent frames."""
        for name, xyz in self.parts:
            if xyz.ndim == 2:
                continue
            i = min(int(frame), len(xyz) - 1)
            j = min(i + 1, len(xyz) - 1)
            pos = xyz[i] + (frame - i) * (xyz[j] - xyz[i])
            self.params[name + ".vertex_positions"] = np.asarray(
                (pos - self.center) * self.scale, np.float32
            ).ravel()
        self.params.update()
        # Use the same sampling pattern for adjacent frames to reduce flicker.
        radiance = mi.render(self.scene, spp=self.spp, seed=31)
        pixels = self.denoise(radiance).array
        # Filmic highlight roll-off in linear RGB followed by display gamma.
        x = dr.maximum(0, pixels * 0.77)
        tone = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
        raw = mi.UInt32(dr.clip(tone, 0.0, 1.0) ** (1 / 2.2) * 255 + 0.5)
        return Image.fromarray(
            raw.numpy().astype("uint8").reshape(self.height, self.width, 3)
        )
