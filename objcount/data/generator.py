"""CLEVR-style synthetic scene generator.

Renders 3D-looking scenes in the style of the CLEVR dataset (Johnson et al.,
2017): spheres, cubes and cylinders in eight colours, two sizes and two
materials (matte rubber / shiny metal) resting on a grey ground plane with
soft shadows and a simple perspective (farther objects are smaller and
higher in the frame).

Real CLEVR images always contain 3-10 objects, so this generator is used to
produce a balanced dataset with exactly 1-5 objects per image.

Rendering is done with a tiny software rasteriser:
  * cubes and cylinders are convex meshes; each visible face is flat-shaded
    with a Lambert + Blinn-Phong model and filled with PIL polygons,
  * spheres are shaded per pixel with NumPy,
  * everything is drawn at 3x resolution and downsampled for anti-aliasing.
"""
from __future__ import annotations

import csv
import json
import math
import os
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

COLORS: Dict[str, Tuple[int, int, int]] = {
    "gray": (87, 87, 87),
    "red": (173, 35, 35),
    "blue": (42, 75, 215),
    "green": (29, 105, 20),
    "brown": (129, 74, 25),
    "purple": (129, 38, 192),
    "cyan": (41, 208, 208),
    "yellow": (255, 238, 51),
}
SHAPES = ("sphere", "cube", "cylinder")
SIZES = {"small": 0.45, "large": 0.75}
MATERIALS = ("rubber", "metal")

PITCH = math.radians(32.0)  # camera looks down at the ground plane


def _normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


# Camera space: x right, y up, z towards the viewer.
LIGHT = _normalize((-0.45, 0.70, 0.55))
HALF_VEC = _normalize(LIGHT + np.array([0.0, 0.0, 1.0]))
AMBIENT, DIFFUSE = 0.38, 0.72

# Unit cube, faces listed in cyclic vertex order.
_CUBE_VERTS = np.array(
    [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
     (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], dtype=np.float64)
_CUBE_FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 3, 7, 4],
               [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7]]

# Visual half-extent of each shape relative to its size, and the factor that
# turns that half-extent into a projected bounding radius.
_HALF_EXTENT = {"sphere": 1.0, "cube": 0.78, "cylinder": 0.8}
_BOUND_FACTOR = {"sphere": 1.0, "cube": 1.45, "cylinder": 1.3}


# --------------------------------------------------------------------------
# Geometry and shading
# --------------------------------------------------------------------------
def _rotation(yaw: float) -> np.ndarray:
    """Object yaw about the vertical axis followed by the camera pitch."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


def _shade(normals: np.ndarray, base: Tuple[int, int, int], material: str) -> np.ndarray:
    """Lambert diffuse + Blinn-Phong specular shading. normals: (..., 3)."""
    base_arr = np.asarray(base, dtype=np.float64)
    diff = np.clip(normals @ LIGHT, 0.0, None)
    spec_angle = np.clip(normals @ HALF_VEC, 0.0, None)
    color = base_arr * (AMBIENT + DIFFUSE * diff)[..., None]
    if material == "metal":
        color = color * 0.8 + 255.0 * 0.85 * (spec_angle ** 40)[..., None]
    else:
        color = color + 255.0 * 0.06 * (spec_angle ** 6)[..., None]
    return np.clip(color, 0, 255)


def _mesh(shape: str, half: float, segments: int = 32):
    """Return (vertices, faces, face_normals) in object space."""
    if shape == "cube":
        verts = _CUBE_VERTS * half
        normals = [_normalize(verts[f].mean(axis=0)) for f in _CUBE_FACES]
        return verts, _CUBE_FACES, normals
    if shape == "cylinder":
        angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        bottom = np.stack([half * np.cos(angles), -half * np.ones_like(angles), half * np.sin(angles)], 1)
        top = bottom.copy()
        top[:, 1] = half
        verts = np.concatenate([bottom, top])
        faces, normals = [], []
        for i in range(segments):
            j = (i + 1) % segments
            faces.append([i, j, segments + j, segments + i])
            mid = (angles[i] + angles[j] + (2 * math.pi if j == 0 else 0)) / 2
            normals.append(np.array([math.cos(mid), 0.0, math.sin(mid)]))
        faces.append(list(range(segments, 2 * segments)))
        normals.append(np.array([0.0, 1.0, 0.0]))
        return verts, faces, normals
    raise ValueError(f"no mesh for shape {shape!r}")


def _draw_mesh(draw: ImageDraw.ImageDraw, obj: dict, pix: float, ss: int) -> None:
    half = SIZES[obj["size"]] * _HALF_EXTENT[obj["shape"]]
    verts, faces, normals = _mesh(obj["shape"], half)
    rot = _rotation(obj["yaw"])
    cam_verts = verts @ rot.T
    cx, cy = obj["center"][0] * ss, obj["center"][1] * ss
    scale = pix * ss
    screen = np.stack([cx + cam_verts[:, 0] * scale, cy - cam_verts[:, 1] * scale], 1)

    visible = []
    for face, normal in zip(faces, normals):
        n_cam = rot @ normal
        if n_cam[2] <= 1e-6:
            continue  # back-facing
        depth = cam_verts[face, 2].mean()
        visible.append((depth, face, n_cam))
    visible.sort(key=lambda t: t[0])  # painter's algorithm
    for _, face, n_cam in visible:
        color = tuple(int(c) for c in _shade(n_cam, COLORS[obj["color"]], obj["material"]))
        draw.polygon([tuple(p) for p in screen[face]], fill=color)


def _draw_sphere(img: Image.Image, obj: dict, pix: float, ss: int) -> None:
    radius = SIZES[obj["size"]] * pix * ss
    cx, cy = obj["center"][0] * ss, obj["center"][1] * ss
    r_int = int(math.ceil(radius)) + 1
    ys, xs = np.mgrid[-r_int:r_int + 1, -r_int:r_int + 1].astype(np.float64)
    # Sample at pixel centres relative to the (sub-pixel) sphere centre.
    ox, oy = cx - math.floor(cx), cy - math.floor(cy)
    dx, dy = xs + 0.5 - ox, ys + 0.5 - oy
    d2 = (dx ** 2 + dy ** 2) / radius ** 2
    mask = d2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - d2, 0.0, None))
    normals = np.stack([dx / radius, -dy / radius, nz], axis=-1)
    rgb = _shade(normals, COLORS[obj["color"]], obj["material"]).astype(np.uint8)
    alpha = (mask * 255).astype(np.uint8)
    patch = Image.fromarray(np.dstack([rgb, alpha]))
    img.paste(patch, (int(math.floor(cx)) - r_int, int(math.floor(cy)) - r_int), patch)


# --------------------------------------------------------------------------
# Scene sampling
# --------------------------------------------------------------------------
def _sample_object(rng: np.random.Generator, width: int, height: int) -> dict:
    gz = float(rng.uniform(0.0, 1.0))  # 0 = far, 1 = near
    gx = float(rng.uniform(-1.0, 1.0))
    shape = str(rng.choice(SHAPES))
    size = str(rng.choice(list(SIZES)))
    scale = 0.70 + 0.55 * gz            # perspective: near objects are larger
    pix = width * 0.11 * scale          # pixels per world unit at this depth
    contact = (width / 2 + gx * width * 0.40 * (0.7 + 0.3 * gz), height * (0.40 + 0.48 * gz))
    half = SIZES[size] * _HALF_EXTENT[shape]
    center = (contact[0], contact[1] - half * math.cos(PITCH) * pix)
    return {
        "shape": shape,
        "color": str(rng.choice(list(COLORS))),
        "size": size,
        "material": str(rng.choice(MATERIALS)),
        "yaw": float(rng.uniform(0, math.pi / 2)),
        "depth": gz,
        "pix": pix,
        "contact": contact,
        "center": center,
        "bound": half * pix * _BOUND_FACTOR[shape],
    }


def sample_scene(rng: np.random.Generator, n_objects: int, width: int, height: int,
                 min_separation: float = 1.0, max_tries: int = 200) -> Optional[List[dict]]:
    """Place ``n_objects`` objects without heavy overlap. Returns None on failure."""
    objects: List[dict] = []
    margin = 2.0
    for _ in range(n_objects):
        for _ in range(max_tries):
            obj = _sample_object(rng, width, height)
            x, y, b = obj["center"][0], obj["center"][1], obj["bound"]
            if x - b < margin or x + b > width - margin or y - b < margin or y + b > height - margin:
                continue
            if all(math.hypot(x - o["center"][0], y - o["center"][1]) >= min_separation * (b + o["bound"])
                   for o in objects):
                objects.append(obj)
                break
        else:
            return None
    return objects


def render_scene(objects: List[dict], width: int, height: int,
                 rng: np.random.Generator, ss: int = 3) -> Image.Image:
    """Render a list of sampled objects to an RGB image of size (width, height)."""
    wb, hb = width * ss, height * ss
    top = rng.uniform(138, 168)
    bottom = top - rng.uniform(18, 36)
    column = np.linspace(top, bottom, hb)[:, None]
    bg = np.repeat(column, wb, axis=1)
    bg = bg + rng.normal(0, 1.5, size=bg.shape)

    # Soft shadows, cast away from the light (to the right and slightly back).
    shadow = Image.new("L", (wb, hb), 0)
    sdraw = ImageDraw.Draw(shadow)
    for obj in objects:
        r = obj["bound"] * ss
        sx, sy = obj["contact"][0] * ss + 0.45 * r, obj["contact"][1] * ss - 0.15 * r
        sdraw.ellipse([sx - 1.1 * r, sy - 0.4 * r, sx + 1.1 * r, sy + 0.4 * r], fill=255)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=2.5 * ss))
    bg *= 1.0 - 0.38 * (np.asarray(shadow, dtype=np.float64) / 255.0)

    gray = np.clip(bg, 0, 255).astype(np.uint8)
    img = Image.fromarray(np.dstack([gray, gray, gray]))
    draw = ImageDraw.Draw(img)
    for obj in sorted(objects, key=lambda o: o["contact"][1]):  # far to near
        if obj["shape"] == "sphere":
            _draw_sphere(img, obj, obj["pix"], ss)
        else:
            _draw_mesh(draw, obj, obj["pix"], ss)
    return img.resize((width, height), Image.LANCZOS)


def generate_image(count: int, seed: int, width: int = 160, height: int = 120):
    """Generate one image with exactly ``count`` objects. Returns (image, objects)."""
    rng = np.random.default_rng(seed)
    while True:
        objects = sample_scene(rng, count, width, height)
        if objects is not None:
            return render_scene(objects, width, height, rng), objects


# --------------------------------------------------------------------------
# Dataset generation
# --------------------------------------------------------------------------
def _scene_record(objects: List[dict]) -> List[dict]:
    keep = ("shape", "color", "size", "material")
    return [{**{k: o[k] for k in keep},
             "pixel_coords": [round(o["center"][0], 2), round(o["center"][1], 2)]}
            for o in objects]


def _worker(job):
    index, count, seed, width, height, image_dir = job
    img, objects = generate_image(count, seed, width, height)
    filename = f"scene_{index:05d}.png"
    img.save(os.path.join(image_dir, filename), optimize=True)
    return {"index": index, "filename": filename, "count": count, "objects": _scene_record(objects)}


def generate_dataset(out_dir: str, samples_per_class: int, min_objects: int = 1,
                     max_objects: int = 5, width: int = 160, height: int = 120,
                     seed: int = 42, workers: Optional[int] = None, log=print) -> str:
    """Generate a class-balanced dataset of PNG images plus labels.csv and scenes.json.

    Each image gets its own seed (``seed + index``), so the dataset is fully
    reproducible regardless of the number of worker processes.
    """
    image_dir = os.path.join(out_dir, "images")
    os.makedirs(image_dir, exist_ok=True)
    counts = np.repeat(np.arange(min_objects, max_objects + 1), samples_per_class)
    np.random.default_rng(seed).shuffle(counts)
    jobs = [(i, int(c), seed * 100_003 + i, width, height, image_dir) for i, c in enumerate(counts)]

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    records = []
    log(f"Generating {len(jobs)} images ({samples_per_class} per class, "
        f"{min_objects}-{max_objects} objects) with {workers} workers...")
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap(_worker, jobs, chunksize=32), 1):
            records.append(rec)
            if i % 2000 == 0 or i == len(jobs):
                log(f"  {i}/{len(jobs)} images")

    with open(os.path.join(out_dir, "labels.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "count"])
        for rec in records:
            writer.writerow([rec["filename"], rec["count"]])
    with open(os.path.join(out_dir, "scenes.json"), "w") as f:
        json.dump({"info": {"generator": "objcount CLEVR-style renderer", "seed": seed,
                            "width": width, "height": height},
                   "scenes": records}, f)
    log(f"Wrote dataset to {out_dir}")
    return out_dir
