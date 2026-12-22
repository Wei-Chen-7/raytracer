"""A small Monte Carlo path tracer for diffuse global illumination.

Where the Whitted renderer follows one deterministic bounce per surface,
this module estimates the rendering equation by random sampling: at every
diffuse hit it samples one cosine-weighted bounce direction (indirect
light) and one direction toward each emissive sphere (direct light, which
is what produces soft shadows from area lights).  Mirrors bounce
specularly; glass picks reflection or refraction at random with the
Fresnel probability.

Two simplifications to know about: only emissive *spheres* are sampled as
lights, so an emissive plane (or a sphere enclosing the scene) looks bright
to the camera but does not illuminate diffuse surfaces; and each material
acts as exactly one of glass, mirror, or diffuse, so ``0 < reflectivity < 1``
is a dimmer mirror here, not a mirror/diffuse blend as in the Whitted renderer.

Paths for the whole image advance together as masked NumPy arrays: one
iteration of the bounce loop moves *every* live path forward by one
vertex, so the cost is a few array operations per bounce instead of a
Python loop per pixel.  Output is linear radiance — gamma-encode it for
display (``save_png(..., gamma=2.2)``).
"""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .geometry import Sphere
from .render import OFFSET_EPS, material_values, nearest_hit
from .scene import Scene
from .vec import normalize, reflect, refract, schlick


def _orthonormal_basis(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing ``w`` (unit, (N, 3)) to a right-handed frame."""
    # Choose the helper axis least aligned with w to stay numerically stable.
    helper = np.where(
        (np.abs(w[..., 0]) > 0.9)[..., None],
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    u = normalize(np.cross(helper, w))
    v = np.cross(w, u)
    return u, v


def _cosine_sample(normals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cosine-weighted directions on the hemisphere around each normal."""
    n = normals.shape[0]
    u1 = rng.random(n)
    u2 = rng.random(n)
    r = np.sqrt(u1)
    phi = 2.0 * np.pi * u2
    local = np.stack(
        [r * np.cos(phi), r * np.sin(phi), np.sqrt(np.clip(1.0 - u1, 0.0, 1.0))],
        axis=-1,
    )
    u, v = _orthonormal_basis(normals)
    return (
        local[..., 0:1] * u + local[..., 1:2] * v + local[..., 2:3] * normals
    )


def _sample_sphere_light(
    points: np.ndarray, light: Sphere, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one direction toward a spherical light from each point.

    Uses uniform sampling of the cone of directions subtended by the
    sphere.  Returns ``(dirs, pdf, valid)``; ``valid`` is False where the
    point is inside the light (no sensible cone).
    """
    to_center = light.center - points
    d2 = np.sum(to_center * to_center, axis=-1)
    valid = d2 > light.radius**2
    cos_max = np.sqrt(np.clip(1.0 - light.radius**2 / np.maximum(d2, 1e-12), 0.0, 1.0))

    u1 = rng.random(points.shape[0])
    u2 = rng.random(points.shape[0])
    cos_theta = 1.0 - u1 * (1.0 - cos_max)
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, 1.0))
    phi = 2.0 * np.pi * u2

    w = normalize(to_center)
    u, v = _orthonormal_basis(w)
    dirs = (
        (sin_theta * np.cos(phi))[:, None] * u
        + (sin_theta * np.sin(phi))[:, None] * v
        + cos_theta[:, None] * w
    )
    solid_angle = 2.0 * np.pi * (1.0 - cos_max)
    pdf = 1.0 / np.maximum(solid_angle, 1e-12)
    return dirs, pdf, valid


def _radiance(
    scene: Scene,
    origins: np.ndarray,
    dirs: np.ndarray,
    max_bounces: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Estimate radiance carried by each ray, shape ``(N, 3)``."""
    n_rays = origins.shape[0]
    color = np.zeros((n_rays, 3))
    throughput = np.ones((n_rays, 3))
    active = np.ones(n_rays, dtype=bool)
    # Emission is added on the first hit and after specular bounces; after a
    # diffuse bounce the direct-light sample already accounted for it.
    count_emission = np.ones(n_rays, dtype=bool)

    lights = [
        obj
        for obj in scene.objects
        if isinstance(obj, Sphere) and np.any(np.asarray(obj.material.emission) > 0)
    ]
    light_indices = [scene.objects.index(l) for l in lights]

    o = origins.copy()
    d = dirs.copy()

    for _ in range(max_bounces + 1):
        if not active.any():
            break
        idx = np.flatnonzero(active)
        t, which = nearest_hit(scene, o[idx], d[idx])

        # Rays that escape pick up the sky and terminate.
        miss = ~np.isfinite(t)
        if miss.any():
            mi = idx[miss]
            color[mi] += throughput[mi] * scene.background_at(d[mi])
            active[mi] = False

        hit = ~miss
        if not hit.any():
            break
        hi = idx[hit]
        ht, hwhich = t[hit], which[hit]
        points = o[hi] + d[hi] * ht[:, None]

        m = len(hi)
        normals = np.zeros((m, 3))
        base = np.zeros((m, 3))
        emission = np.zeros((m, 3))
        reflectivity = material_values(scene, "reflectivity")[hwhich]
        transparency = material_values(scene, "transparency")[hwhich]
        ior = material_values(scene, "refractive_index")[hwhich]
        for i, obj in enumerate(scene.objects):
            sel = hwhich == i
            if not sel.any():
                continue
            sel_points = points[sel]
            normals[sel] = obj.normal_at(sel_points)
            base[sel] = obj.material.color_at(sel_points)
            emission[sel] = np.asarray(obj.material.emission, dtype=np.float64)

        entering = np.sum(d[hi] * normals, axis=-1) < 0.0
        n_sh = np.where(entering[:, None], normals, -normals)

        # Emissive hits contribute and end the path.
        emissive = np.any(emission > 0.0, axis=-1)
        if emissive.any():
            ei = hi[emissive]
            add = np.where(
                count_emission[ei][:, None], emission[emissive], 0.0
            )
            color[ei] += throughput[ei] * add
            active[ei] = False

        live = ~emissive
        glass = live & (transparency > 0.0)
        mirror = live & (reflectivity > 0.0) & ~glass
        diffuse = live & ~glass & ~mirror

        # --- Diffuse: direct light sample + cosine-weighted bounce -----
        if diffuse.any():
            di = hi[diffuse]
            dp = points[diffuse]
            dn = n_sh[diffuse]
            albedo = base[diffuse]

            for light, li in zip(lights, light_indices, strict=True):
                l_dirs, pdf, valid = _sample_sphere_light(dp, light, rng)
                cos_surf = np.sum(dn * l_dirs, axis=-1)
                candidate = valid & (cos_surf > 0.0)
                if not candidate.any():
                    continue
                shadow_o = dp[candidate] + dn[candidate] * OFFSET_EPS
                st, swhich = nearest_hit(scene, shadow_o, l_dirs[candidate])
                visible = np.isfinite(st) & (swhich == li)
                if not visible.any():
                    continue
                ci = np.flatnonzero(candidate)[visible]
                # BRDF (albedo/pi) * cos / pdf, with L_e from the light.
                weight = (cos_surf[ci] / (np.pi * pdf[ci]))[:, None]
                contrib = (
                    throughput[di[ci]]
                    * albedo[ci]
                    * weight
                    * np.asarray(light.material.emission, dtype=np.float64)
                )
                color[di[ci]] += contrib

            # Indirect bounce: with cosine-weighted sampling the cos/pdf
            # terms cancel and the throughput just picks up the albedo.
            bounce = _cosine_sample(dn, rng)
            o[di] = dp + dn * OFFSET_EPS
            d[di] = bounce
            throughput[di] *= albedo
            count_emission[di] = False

        # --- Mirror: deterministic specular bounce ----------------------
        if mirror.any():
            mi_ = hi[mirror]
            r = reflect(d[mi_], n_sh[mirror])
            o[mi_] = points[mirror] + n_sh[mirror] * OFFSET_EPS
            d[mi_] = r
            throughput[mi_] *= base[mirror] * reflectivity[mirror][:, None]
            count_emission[mi_] = True

        # --- Glass: choose reflect/refract with Fresnel probability ----
        if glass.any():
            gi = hi[glass]
            gd = d[gi]
            gn = n_sh[glass]
            gp = points[glass]
            n1 = np.where(entering[glass], 1.0, ior[glass])
            n2 = np.where(entering[glass], ior[glass], 1.0)
            cos_i = np.clip(-np.sum(gd * gn, axis=-1), 0.0, 1.0)
            sin2_t = (n1 / n2) ** 2 * (1.0 - cos_i**2)
            tir = sin2_t > 1.0
            cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, 1.0))
            fresnel = schlick(np.where(n1 <= n2, cos_i, cos_t), n1, n2)
            fresnel = np.where(tir, 1.0, fresnel)

            pick_reflect = rng.random(len(gi)) < fresnel
            r_dir = reflect(gd, gn)
            t_dir, _ = refract(gd, gn, n1 / n2)
            new_d = np.where(pick_reflect[:, None], r_dir, t_dir)
            offset = np.where(pick_reflect[:, None], gn, -gn) * OFFSET_EPS
            o[gi] = gp + offset
            d[gi] = new_d
            # Sampling by the Fresnel probability cancels it from the
            # throughput; transmission picks up the glass tint.
            tint = np.where(pick_reflect[:, None], 1.0, base[glass])
            throughput[gi] *= tint * transparency[glass][:, None]
            count_emission[gi] = True

    return color


def render_path(
    scene: Scene,
    camera: Camera,
    width: int,
    height: int,
    samples: int = 64,
    max_bounces: int = 4,
    rng: np.random.Generator | None = None,
    callback=None,
) -> np.ndarray:
    """Path-trace the scene to a linear ``(height, width, 3)`` image.

    Samples accumulate progressively one pass at a time; ``callback``
    (if given) receives ``(pass_index, running_average)`` after each pass,
    which is handy for previews or convergence plots.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    accum = np.zeros((height, width, 3))
    for s in range(samples):
        origins, dirs = camera.rays(width, height, samples=1, rng=rng, jitter=True)
        radiance = _radiance(
            scene, origins.reshape(-1, 3), dirs.reshape(-1, 3), max_bounces, rng
        )
        accum += radiance.reshape(height, width, 3)
        if callback is not None:
            callback(s, accum / (s + 1))
    return accum / samples
