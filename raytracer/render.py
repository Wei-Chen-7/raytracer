"""The Whitted-style recursive ray tracer.

The classic algorithm (Whitted 1980): shoot a ray per pixel, shade the
nearest hit with Lambertian diffuse + Blinn-Phong specular terms, cast a
shadow ray toward each light, and recurse for mirror reflection and
refraction.  Instead of tracing one ray at a time, every function here
works on *batches* of rays stored as ``(N, 3)`` arrays, so a whole image
(and each recursive bounce) is a few NumPy operations.  Recursion operates
on the shrinking subset of rays that actually hit reflective or
transparent surfaces.
"""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .scene import Scene
from .vec import dot, normalize, reflect, refract, schlick

# Secondary rays (shadow/reflection/refraction) start this far along the
# surface normal to avoid re-hitting the surface they left ("shadow acne").
OFFSET_EPS = 1e-4


def nearest_hit(scene: Scene, origins: np.ndarray, dirs: np.ndarray):
    """Nearest intersection along each ray.

    Returns ``(t, index)`` where ``t`` is the hit distance (``np.inf`` for
    misses) and ``index`` the position of the hit object in
    ``scene.objects`` (meaningless where ``t`` is inf).
    """
    ts = np.stack([obj.intersect(origins, dirs) for obj in scene.objects])
    return ts.min(axis=0), ts.argmin(axis=0)


def light_transmission(scene: Scene, origins: np.ndarray, dirs: np.ndarray,
                       max_dist: np.ndarray) -> np.ndarray:
    """Fraction of light surviving along each shadow ray, shape ``(N,)``.

    Opaque occluders block the light entirely (hard shadows); transparent
    occluders scale it by their transparency, a cheap approximation that
    lets glass cast believable light shadows.
    """
    trans = np.ones(origins.shape[0])
    for obj in scene.objects:
        t = obj.intersect(origins, dirs)
        blocking = t < max_dist - OFFSET_EPS
        if blocking.any():
            trans[blocking] *= obj.material.transparency
    return trans


def trace(scene: Scene, origins: np.ndarray, dirs: np.ndarray, depth: int) -> np.ndarray:
    """Trace a batch of rays and return their colors, shape ``(N, 3)``.

    ``depth`` is the number of reflection/refraction bounces still allowed.
    """
    n_rays = origins.shape[0]
    colors = np.zeros((n_rays, 3))
    if n_rays == 0 or not scene.objects:
        if n_rays:
            colors[:] = scene.background_at(dirs)
        return colors

    t, obj_index = nearest_hit(scene, origins, dirs)
    hit = np.isfinite(t)
    colors[~hit] = scene.background_at(dirs[~hit])
    if not hit.any():
        return colors

    # Gather the subset of rays that hit something.
    o, d = origins[hit], dirs[hit]
    points = o + d * t[hit][:, None]
    which = obj_index[hit]
    m = len(points)

    # Per-ray material properties, filled object by object (scenes have few
    # objects, so this loop is cheap; the per-ray work stays vectorized).
    normals = np.zeros((m, 3))
    base = np.zeros((m, 3))
    k_ambient = np.zeros(m)
    k_diffuse = np.zeros(m)
    k_specular = np.zeros(m)
    shininess = np.ones(m)
    reflectivity = np.zeros(m)
    transparency = np.zeros(m)
    ior = np.ones(m)
    for i, obj in enumerate(scene.objects):
        sel = which == i
        if not sel.any():
            continue
        mat = obj.material
        normals[sel] = obj.normal_at(points[sel])
        base[sel] = mat.color_at(points[sel])
        k_ambient[sel] = mat.ambient
        k_diffuse[sel] = mat.diffuse
        k_specular[sel] = mat.specular
        shininess[sel] = mat.shininess
        reflectivity[sel] = mat.reflectivity
        transparency[sel] = mat.transparency
        ior[sel] = mat.refractive_index

    # Shading normal: geometric normal flipped to oppose the incoming ray,
    # so rays hitting a surface from inside/behind still shade correctly.
    entering = np.sum(d * normals, axis=-1) < 0.0
    n_sh = np.where(entering[:, None], normals, -normals)

    # --- Local Blinn-Phong shading -------------------------------------
    diffuse_light = np.zeros((m, 3))
    specular_light = np.zeros((m, 3))
    shadow_origins = points + n_sh * OFFSET_EPS
    for light in scene.lights:
        to_light = light.position - points
        dist = np.linalg.norm(to_light, axis=-1)
        l_dir = to_light / dist[:, None]
        visible = light_transmission(scene, shadow_origins, l_dir, dist)
        radiance = (light.intensity * visible)[:, None] * light.color

        n_dot_l = np.clip(np.sum(n_sh * l_dir, axis=-1), 0.0, None)
        diffuse_light += n_dot_l[:, None] * radiance

        halfway = normalize(l_dir - d)
        n_dot_h = np.clip(np.sum(n_sh * halfway, axis=-1), 0.0, None)
        specular_light += (n_dot_h**shininess)[:, None] * radiance

    local_diffuse = base * (k_ambient[:, None] + k_diffuse[:, None] * diffuse_light)
    local_specular = k_specular[:, None] * specular_light

    out = local_diffuse + local_specular

    # --- Recursive reflection and refraction ---------------------------
    if depth > 0:
        glass = transparency > 0.0
        mirror = (reflectivity > 0.0) & ~glass

        if mirror.any():
            r_dir = reflect(d[mirror], n_sh[mirror])
            r_org = points[mirror] + n_sh[mirror] * OFFSET_EPS
            reflected = trace(scene, r_org, r_dir, depth - 1)
            w = reflectivity[mirror][:, None]
            out[mirror] = (
                (1.0 - w) * local_diffuse[mirror]
                + w * base[mirror] * reflected
                + local_specular[mirror]
            )

        if glass.any():
            gd, gn = d[glass], n_sh[glass]
            g_points = points[glass]
            n1 = np.where(entering[glass], 1.0, ior[glass])
            n2 = np.where(entering[glass], ior[glass], 1.0)

            cos_i = np.clip(-np.sum(gd * gn, axis=-1), 0.0, 1.0)
            sin2_t = (n1 / n2) ** 2 * (1.0 - cos_i**2)
            tir = sin2_t > 1.0
            cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, 1.0))
            # Schlick needs the angle on the denser side of the interface.
            fresnel = schlick(np.where(n1 <= n2, cos_i, cos_t), n1, n2)
            fresnel = np.where(tir, 1.0, fresnel)

            r_dir = reflect(gd, gn)
            r_org = g_points + gn * OFFSET_EPS
            reflected = trace(scene, r_org, r_dir, depth - 1)

            refracted = np.zeros_like(reflected)
            if (~tir).any():
                t_dir, _ = refract(gd[~tir], gn[~tir], (n1 / n2)[~tir])
                t_org = g_points[~tir] - gn[~tir] * OFFSET_EPS
                refracted[~tir] = trace(scene, t_org, t_dir, depth - 1) * base[glass][~tir]

            f = fresnel[:, None]
            glass_color = f * reflected + (1.0 - f) * refracted
            w = transparency[glass][:, None]
            out[glass] = (
                (1.0 - w) * local_diffuse[glass]
                + w * glass_color
                + local_specular[glass]
            )

    colors[hit] = out
    return colors


def render(
    scene: Scene,
    camera: Camera,
    width: int,
    height: int,
    samples: int = 1,
    max_depth: int = 3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render the scene to a ``(height, width, 3)`` float image in [0, 1].

    ``samples`` rays are traced per pixel (jittered when > 1) and averaged
    for anti-aliasing; ``max_depth`` bounds the reflection/refraction
    recursion.
    """
    origins, dirs = camera.rays(width, height, samples=samples, rng=rng)
    flat_colors = trace(
        scene, origins.reshape(-1, 3), dirs.reshape(-1, 3), max_depth
    )
    image = flat_colors.reshape(samples, height, width, 3).mean(axis=0)
    return np.clip(image, 0.0, 1.0)
