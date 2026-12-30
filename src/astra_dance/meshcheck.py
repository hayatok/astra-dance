"""Blender の検査処理が評価済みの物体同士の交差と、指定した靴底の高さを測ります。"""

from contextlib import ExitStack

import numpy as np

_IDENTITY = np.eye(4)
_ISOLATED = (
    "予備検査は指定外のメッシュを一時的に隠しました。別の物体を使う変形や制約の結果が変わる場合があります。"
    "担当者は最終確認時に isolate_parts を false にして同じ範囲を再検査してください。"
)


def _world(mesh, transform):
    """処理は Blender の位置属性を読み出し、物体の移動、回転、拡大縮小を適用します。"""
    points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    layer = mesh.attributes.get("position")
    if layer is not None and layer.domain == "POINT" and len(layer.data) == len(points):
        layer.data.foreach_get("vector", points.ravel())
    else:
        mesh.vertices.foreach_get("co", points.ravel())
    if np.array_equal(transform, _IDENTITY):
        return points
    return points @ transform[:3, :3].T + transform[:3, 3]


def _face_triangles(mesh, indices):
    """処理は交差した面に属する三角形だけを、Blender が分割した順序で読み出します。"""
    triangles = mesh.loop_triangles
    selected = []
    for i in sorted(indices):
        if not 0 <= i < len(mesh.polygons):
            return None
        face = mesh.polygons[i]
        # 各面では三角形の数が面の隅の数より二つ少ないため、処理は前の面を順に走査せずに済みます。
        start = face.loop_start - 2 * i
        stop = start + face.loop_total - 2
        if not 0 <= start < stop <= len(triangles):
            return None
        for j in range(start, stop):
            triangle = triangles[j]
            if triangle.polygon_index != i:
                return None
            selected.append(tuple(triangle.vertices))
    return np.asarray(selected, dtype=np.int32)


class _Mesh:
    """処理は同じフレーム内で物体の座標と探索結果を共有します。"""

    def __init__(self, obj, graph, bvh):
        current = obj.evaluated_get(graph)
        self.obj = obj
        self.graph = graph
        self.bvh = bvh
        self.mesh = current.data
        transform = np.asarray(current.matrix_world)
        self.xyz = _world(self.mesh, transform)
        if not len(self.xyz):
            raise ValueError(
                f"メッシュ {obj.name} が空です。担当者は検査するオブジェクトの表示設定を確認してください。"
            )
        self.lo = np.array([axis.min() for axis in self.xyz.T])
        self.hi = np.array([axis.max() for axis in self.xyz.T])
        if not np.isfinite([self.lo, self.hi]).all():
            raise ValueError(f"担当者は {obj.name} の頂点座標と拡大率が有限の値かどうかを確認してください。")
        self.identity = np.array_equal(transform, _IDENTITY)
        self.native = self.full = None

    def _native(self):
        if self.native is None:
            self.native = self.bvh.FromObject(self.obj, self.graph)
        return self.native

    def _full(self):
        if self.full is None:
            triangles = self.mesh.loop_triangles
            tri = np.empty((len(triangles), 3), dtype=np.int32)
            triangles.foreach_get("vertices", tri.ravel())
            self.full = self.bvh.FromPolygons(self.xyz.tolist(), tri.tolist(), all_triangles=True)
        return self.full

    def _selected(self, faces):
        if self.full is not None or len(faces) * 4 >= len(self.mesh.polygons):
            return self._full()
        tri = _face_triangles(self.mesh, faces)
        if tri is None:
            return self._full()
        ids, indices = np.unique(tri.ravel(), return_inverse=True)
        return self.bvh.FromPolygons(
            self.xyz[ids].tolist(), indices.reshape(-1, 3).tolist(), all_triangles=True
        )

    def count(self, other):
        if not self.mesh.polygons or not other.mesh.polygons:
            return 0
        if np.any(self.lo > other.hi) or np.any(other.lo > self.hi):
            return 0
        if not self.identity or not other.identity:
            return len(self._full().overlap(other._full()))
        # FromObject は物体固有の座標で面の組を返します。処理は座標変換が恒等のときだけ候補に使います。
        try:
            left, right = self._native(), other._native()
        except (RuntimeError, ValueError):
            left = right = None
        if left is None or right is None:
            return len(self._full().overlap(other._full()))
        pairs = left.overlap(right)
        if not pairs:
            return 0
        # 両方が三角形だけでできている場合、面の組は三角形の組と一対一に対応します。
        if all(len(part.mesh.loop_triangles) == len(part.mesh.polygons) for part in (self, other)):
            return len(pairs)
        left = self._selected({a for a, _ in pairs})
        right = other._selected({b for _, b in pairs})
        return len(left.overlap(right))


def _hide_others(scene, names, restore):
    count = 0
    for obj in scene.objects:
        if obj.type != "MESH" or obj.name in names or obj.hide_viewport:
            continue
        if obj.is_property_readonly("hide_viewport"):
            continue
        restore.callback(setattr, obj, "hide_viewport", False)
        obj.hide_viewport = True
        count += 1
    return count


def _clearance(frames, trace, contact):
    heights = np.asarray(trace)
    mask = np.asarray(contact, bool)[np.asarray(frames) - 1]
    return {
        "min_height": float(heights.min()),
        "min_frame": int(frames[int(heights.argmin())]),
        "max_abs_contact_height": float(np.max(np.abs(heights[mask]))) if np.any(mask) else None,
        "trace": [{"frame": f, "height": z} for f, z in zip(frames, trace)],
    }


def audit(rig, motion, options, bound):
    """処理は指定された部品の組の交差と靴底の最低点を調べ、元の表示とフレームを復元します。"""
    import bpy
    from mathutils.bvhtree import BVHTree

    scene = bpy.context.scene
    groups = options.get("parts", {})
    soles = options.get("soles", {})
    frames = options["frames"]
    names = {x for collection in [*groups.values(), *soles.values()] for x in collection}
    inputs = {}
    for name in sorted(names):
        obj = scene.objects.get(name)
        if not obj or obj.type != "MESH" or not bound(obj, rig):
            raise ValueError(f"担当者はメッシュ {name} の名前と骨格の関連付けを確認してください。")
        inputs[name] = obj
    hits = [
        {"pair": pair, "frames": [], "max_intersecting_triangles": 0} for pair in options.get("pairs", [])
    ]
    traces = {side: [] for side in soles}
    result = {"samples": len(frames), "tested_frames": frames, "intersections": hits, "soles": {}}
    if not hits and not soles:
        return result
    with ExitStack() as restore:
        restore.callback(scene.frame_set, scene.frame_current, subframe=scene.frame_subframe)
        if options.get("isolate_parts"):
            result["isolated_meshes"] = _hide_others(scene, names, restore)
            result["warnings"] = [_ISOLATED]
        needed = {obj for h in hits for group in h["pair"] for obj in groups[group]}
        needed.update(obj for objects in soles.values() for obj in objects)
        for f in frames:
            scene.frame_set(f)
            graph = bpy.context.evaluated_depsgraph_get()
            geo = {name: _Mesh(inputs[name], graph, BVHTree) for name in needed}
            for record in hits:
                first, second = record["pair"]
                count = sum(geo[a].count(geo[b]) for a in groups[first] for b in groups[second])
                if count:
                    record["frames"].append(f)
                    record["max_intersecting_triangles"] = max(count, record["max_intersecting_triangles"])
            for side, objects in soles.items():
                z = min(float(geo[name].lo[2]) for name in objects)
                traces[side].append(z - motion["rig"]["floor"])
            del geo
    for side, trace in traces.items():
        result["soles"][side] = _clearance(frames, trace, motion["contact"][side])
    return result
