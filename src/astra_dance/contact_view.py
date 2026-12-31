"""検査処理は交差した三角形の交線を標本化し、シーンのカメラと手前の面を調べます。"""

from __future__ import annotations

from collections import Counter

import numpy as np

_ORDER = ("no_nearer_face", "unknown", "nearer_face", "outside")


def _slice(tri, distance):
    """処理は三角形の各辺から、相手の平面上にある点を選びます。"""
    eps = 1.0e-10
    contacts = [tri[i] for i in range(3) if abs(distance[i]) <= eps]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = distance[i], distance[j]
        if min(a, b) < -eps and max(a, b) > eps:
            contacts.append(tri[i] + (tri[j] - tri[i]) * (a / (a - b)))
    return contacts


def midpoint(left, right):
    """処理は二平面の交線上で両三角形の区間が重なる部分の中点を求めます。"""
    a, b = np.asarray(left, float), np.asarray(right, float)
    origin = a[0]
    scale = np.ptp(np.vstack((a, b)), axis=0).max()
    if not np.isfinite(scale) or scale <= 0:
        return None
    a, b = (a - origin) / scale, (b - origin) / scale
    na = np.cross(a[1] - a[0], a[2] - a[0])
    nb = np.cross(b[1] - b[0], b[2] - b[0])
    la, lb = np.linalg.norm(na), np.linalg.norm(nb)
    if min(la, lb) < 1.0e-12:
        return None
    na, nb = na / la, nb / lb
    line = np.cross(na, nb)
    length = np.linalg.norm(line)
    if length < 1.0e-8:
        return None
    line /= length
    first = _slice(a, (a - b[0]) @ nb)
    second = _slice(b, (b - a[0]) @ na)
    if not first or not second:
        return None
    x, y = np.asarray(first) @ line, np.asarray(second) @ line
    low, high = max(x.min(), y.min()), min(x.max(), y.max())
    if low > high + 1.0e-10:
        return None
    return origin + scale * (first[0] + line * ((low + high) * 0.5 - x[0]))


def _sample(items, limit):
    n = len(items)
    count = min(n, limit)
    return [items[(2 * i + 1) * n // (2 * count)] for i in range(count)]


def _status(sample):
    if sample["projection"] == "outside":
        return "outside"
    return sample["occlusion"] if sample["projection"] == "inside" else "unknown"


def preview(rows, name):
    """処理は手前の面を検出しなかった時刻から試写候補を選びます。"""
    best = min(rows, key=lambda row: _ORDER.index(row["status"]))
    point = next(item for item in best["samples"] if _status(item) == best["status"])
    info = {
        "camera": name,
        "active": best["active"],
        "preview_frame": best["frame"],
        "frame_counts": dict(Counter(row["status"] for row in rows)),
    }
    return {
        **info,
        **{key: point[key] for key in ("projection", "occlusion", "uv", "blocker", "reason") if key in point},
    }


def _trace(scene, graph, camera, candidate, sample):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    if camera.data.type not in ("PERSP", "ORTHO") or scene.render.use_multiview:
        sample["reason"] = "unsupported_camera"
        return
    point = Vector(candidate)
    try:
        x, y, depth = world_to_camera_view(scene, camera, point)
    except (RuntimeError, ValueError, ZeroDivisionError):
        sample["reason"] = "projection_failed"
        return
    if not np.isfinite([x, y, depth]).all():
        sample["reason"] = "projection_failed"
        return
    sample["depth"] = depth
    sample["uv"] = [x, y]
    render = scene.render
    inside = 0 <= x <= 1 and 0 <= y <= 1 and camera.data.clip_start <= depth <= camera.data.clip_end
    if render.use_border:
        inside = (
            inside
            and render.border_min_x <= x <= render.border_max_x
            and render.border_min_y <= y <= render.border_max_y
        )
    if not inside:
        sample["projection"] = "outside"
        return
    sample.update(projection="inside", occlusion="unknown")
    if any(scene.objects[key].evaluated_get(graph).hide_render for key in sample["objects"]):
        sample["reason"] = "target_hidden_for_render"
        return
    # 処理はカメラの手前側の描画限界から調べ、限界よりカメラに近い面を除きます。
    near = camera.data.clip_start
    if camera.data.type == "PERSP":
        origin = camera.matrix_world.translation.lerp(point, near / depth)
    else:
        origin = point + camera.matrix_world.to_3x3().col[2].normalized() * (depth - near)
    direction = point - origin
    distance = direction.length
    # Blender の単精度座標で候補点自身を手前の面と誤認しないように、終端の誤差幅を除きます。
    gap = 32 * float(np.finfo(np.float32).eps) * max(distance, origin.length, point.length)
    if distance <= gap:
        sample["reason"] = "near_clip"
        return
    sample["tolerance"] = gap
    try:
        found, location, _, _, obj, _ = scene.ray_cast(
            graph, origin, direction.normalized(), distance=distance - gap
        )
    except RuntimeError:
        sample["reason"] = "ray_cast_failed"
        return
    if not found:
        sample["occlusion"] = "no_nearer_face"
        return
    if obj is None:
        sample["reason"] = "unresolved_object"
        return
    sample["blocker"] = obj.name
    sample["gap"] = (point - location).length
    if obj.evaluated_get(graph).hide_render:
        sample["reason"] = "blocker_hidden_for_render"
    else:
        sample["occlusion"] = "nearer_face"


class Camera:
    """処理は指定されたカメラを保持し、交差したフレームで位置と投影条件を読み直します。"""

    def __init__(self, scene, config):
        self.scene = scene
        self.source = scene.objects.get(config["name"])
        if self.source is None or self.source.type != "CAMERA":
            raise ValueError(
                "担当者は contact_camera.name に対象シーンにあるカメラの物体名を指定してください。"
            )
        self.limit = config.get("max_samples", 3)
        render = scene.render
        self.info = {
            "name": self.source.name,
            "max_samples": self.limit,
            "method": "segment_midpoint",
            "resolution": [render.resolution_x, render.resolution_y],
            "pixel_aspect": [render.pixel_aspect_x, render.pixel_aspect_y],
            "note": "処理は指定カメラから交線の候補点までの面を調べました。担当者は透過、輪郭と最終映像を確認してください。",
        }

    def samples(self, materials):
        return Samples(self, materials)


class Samples:
    """処理は一つのフレームの一組について、物体ごとに選んだ候補点から検査対象を絞ります。"""

    def __init__(self, camera, materials):
        self.camera = camera
        self.materials = materials
        self.items = []

    def __call__(self, left, right, pairs, left_ids=None, right_ids=None):
        if self.materials is not None:
            self.materials(left, right, pairs, left_ids, right_ids)
        for i, j in _sample(sorted(pairs), self.camera.limit):
            a = int(i if left_ids is None else left_ids[i])
            b = int(j if right_ids is None else right_ids[j])
            self.items.append((left, right, a, b))

    def measure(self, graph, frame, count):
        scene = self.camera.scene
        camera = self.camera.source.evaluated_get(graph)
        samples = []
        for left, right, a, b in _sample(self.items, self.camera.limit):
            item = {
                "objects": [left.obj.name, right.obj.name],
                "triangles": [a, b],
                "projection": "unknown",
                "occlusion": "not_tested",
            }
            samples.append(item)
            if not (0 <= a < len(left.mesh.loop_triangles) and 0 <= b < len(right.mesh.loop_triangles)):
                item["reason"] = "invalid_triangle"
                continue
            if self.materials is not None:
                item["materials"] = [left.material(a), right.material(b)]
            x = left.mesh.loop_triangles[a].vertices
            y = right.mesh.loop_triangles[b].vertices
            candidate = midpoint(left.xyz[list(x)], right.xyz[list(y)])
            if candidate is None:
                item["reason"] = "ambiguous_intersection"
                continue
            item["point"] = candidate.tolist()
            _trace(scene, graph, camera, candidate, item)
        self.items.clear()
        return {
            "frame": frame,
            "active": scene.camera == self.camera.source,
            "camera_type": camera.data.type,
            "triangle_pairs": count,
            "samples": samples,
            "status": min(map(_status, samples), key=_ORDER.index),
        }
