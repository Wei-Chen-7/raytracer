# raytracer

A CPU ray tracer written in Python and NumPy. It implements the classic
Whitted (1980) recursive algorithm — diffuse and specular shading, hard
shadows, mirror reflection, and refraction — plus a small Monte Carlo path
tracer for soft shadows and global illumination. Images are saved as PNGs
with Pillow.

![Showcase render: colored spheres on a checkerboard](figures/render.png)

The per-pixel work is vectorized: rays for the whole image are stored as
`(N, 3)` NumPy arrays and every stage — intersection, shading, shadow
tests, recursive bounces — operates on entire batches at once. The
900×560 image above, with 4 samples per pixel and 4 bounces of recursion,
renders in about 5 seconds on one laptop core. A per-pixel Python loop
doing the same work would take minutes.

## How it works

Ray tracing answers one question per pixel: *what does the camera see
along this direction, and how much light reaches that point?*

1. **Primary rays.** A pinhole camera shoots a ray from the eye through
   each pixel of an image plane (`camera.py`). With anti-aliasing enabled,
   several jittered rays per pixel are traced and averaged.
2. **Intersection.** Each ray is tested against every object for the
   nearest hit. Spheres reduce to a quadratic in the ray parameter *t*;
   planes to a single division (`geometry.py`).
3. **Local shading.** The hit point is shaded with the Blinn–Phong model:
   an ambient term, Lambertian diffuse (`max(n·l, 0)`), and a specular
   highlight (`max(n·h, 0)^shininess`) per light (`render.py`).
4. **Shadows.** Before adding a light's contribution, a shadow ray is cast
   from the hit point toward the light; an occluder in between kills (or,
   for transparent occluders, attenuates) that light.
5. **Reflection and refraction.** Mirror-like surfaces spawn a reflected
   ray `r = d − 2(d·n)n`; transparent surfaces additionally spawn a
   refracted ray via Snell's law, with the energy split between the two
   given by the Fresnel term (Schlick's approximation). These recurse up
   to a fixed depth, and the recursion operates on the shrinking *batch*
   of rays that hit such surfaces, so it stays vectorized.

The result of steps 3–5 for a scene with glass and steel spheres:

![Glass and steel spheres over a checkerboard](figures/glass.png)

The glass sphere behaves like a lens (the checkerboard appears inverted
through it) and reflects the sky at grazing angles, exactly as the Fresnel
equations say it should.

### Path tracing

The Whitted model only knows about point lights and perfect mirrors, so its
shadows have razor edges and diffuse surfaces never receive bounced light.
`pathtrace.py` adds a stochastic estimator of the full rendering equation:
at each diffuse hit it samples one direction toward each area light (soft
shadows) and one cosine-weighted bounce direction (indirect light), and
averages a few hundred such paths per pixel. Glass picks reflection or
refraction at random with the Fresnel probability.

![Path-traced scene with soft shadows and color bleeding](figures/pathtraced.png)

Note the soft shadow edges under the spheres and the red/green tint the
walls bleed onto the floor and the white sphere — neither effect is
possible in the Whitted renderer.

## Usage

```bash
pip install -e .
python examples/render_showcase.py    # -> figures/render.png
python examples/render_glass.py       # -> figures/glass.png
python examples/render_pathtraced.py  # -> figures/pathtraced.png (slowest)
```

A minimal scene from scratch:

```python
from raytracer import Camera, Material, Plane, PointLight, Scene, Sphere, render, save_png

scene = Scene(
    objects=[
        Plane((0, 0, 0), (0, 1, 0), Material(color=(0.9, 0.9, 0.9), checker=(0.2, 0.2, 0.2))),
        Sphere((0, 1, -4), 1.0, Material(color=(0.8, 0.2, 0.2), reflectivity=0.2)),
    ],
    lights=[PointLight(position=(4, 6, 0))],
    background=(0.4, 0.6, 0.9),
)
camera = Camera(position=(0, 1.5, 1), look_at=(0, 1, -4), fov=50)
image = render(scene, camera, width=640, height=400, samples=4, max_depth=3)
save_png(image, "out.png")
```

## Testing

The geometry and shading math is what makes a ray tracer correct, so that
is what the tests pin down:

- **Vector math** (`test_vec.py`): `normalize`, `dot`, the reflection
  formula, Snell's law at known angles, total internal reflection, and
  Schlick's approximation, all against hand-computed values.
- **Intersections** (`test_geometry.py`): ray–sphere hit/miss/tangent/
  inside-the-sphere and ray–plane cases with hand-computed distances.
- **Rendering** (`test_render.py`): a tiny known scene whose center pixel
  color is derived by hand; shadowed vs. lit points; mirror reflection
  returning the reflected object's color; glass passing the background
  through at normal incidence; output shape/range/no-NaN checks.
- **Path tracing** (`test_pathtrace.py`): statistical checks — a furnace
  test (sphere under uniform sky must equal albedo × sky exactly) and
  direct lighting against the analytic irradiance of a spherical lamp.

```bash
pip install -e ".[dev]"
pytest
```

CI runs the suite on every push (`.github/workflows/ci.yml`).

## Limitations

This is a learning/portfolio project, not a production renderer: only
spheres and infinite planes (no meshes), no acceleration structures (fine
for a handful of objects since intersection is vectorized over rays, not
objects), no textures beyond a procedural checkerboard, no depth of field,
and the path tracer's simple sampling gets noisy in hard-to-reach lighting.
In the path tracer only emissive spheres light other surfaces (emissive
planes do not), and a partly reflective material acts as a dimmer mirror
rather than a mirror/diffuse blend.

## License

MIT — see [LICENSE](LICENSE).
