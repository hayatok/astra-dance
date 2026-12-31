"""Blender の検査処理が変形後の物体同士の交差と、靴底や膝の表面の高さを測ります。"""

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


def _face_triangles(mesh, indices, triangle_ids=None):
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
            if triangle_ids is not None:
                triangle_ids.append(j)
    return np.asarray(selected, dtype=np.int32)


def _by_material(outlines, totals, frame):
    """処理は交差した三角形の組ごとに材質を照合し、同時に起きた別の種類の交差も残します。"""
    def collect(left, right, pairs, left_ids=None, right_ids=None):
        for i, j in pairs:
            a = left.material(i if left_ids is None else left_ids[i])
            b = right.material(j if right_ids is None else right_ids[j])
            if a is None or b is None:
                kind = "unknown"
            elif a in outlines or b in outlines:
                kind = "outline"
            else:
                kind = "surface"
            row = totals[kind]
            row["triangle_pairs"] += 1
            if not row["frames"] or row["frames"][-1] != frame:
                row["frames"].append(frame)
    return collect


class _Mesh:
    """処理は同じフレーム内で物体の座標と探索結果を共有します。"""

    def __init__(self, obj, graph, bvh, *, allow_empty=False, track_materials=False):
        current = obj.evaluated_get(graph)
        self.obj = obj
        self.graph = graph
        self.bvh = bvh
        self.mesh = current.data
        self.materials = None
        if track_materials:
            self.materials = tuple(slot.material.name if slot.material else None for slot in current.material_slots)
        self.surface = None
        self.regions = {}
        self.tri = None
        transform = np.asarray(current.matrix_world)
        self.xyz = _world(self.mesh, transform)
        if not len(self.xyz):
            if allow_empty:
                return
            raise ValueError(
                f"メッシュ {obj.name} が空です。担当者は検査するオブジェクトの表示設定を確認してください。"
            )
        self.lo = np.array([axis.min() for axis in self.xyz.T])
        self.hi = np.array([axis.max() for axis in self.xyz.T])
        if not np.isfinite([self.lo, self.hi]).all():
            raise ValueError(f"担当者は {obj.name} の頂点座標と拡大率が有限の値かどうかを確認してください。")
        self.identity = np.array_equal(transform, _IDENTITY)
        self.native = self.full = None

    def material(self, triangle_id):
        triangles = self.mesh.loop_triangles
        if not 0 <= triangle_id < len(triangles):
            return None
        index = triangles[int(triangle_id)].material_index
        return self.materials[index] if 0 <= index < len(self.materials) else None

    def nearby(self, center, radius):
        """処理は球の内側で、面の一部を構成する頂点を低い順に返します。"""
        if not len(self.xyz) or np.any(self.lo > center + radius) or np.any(self.hi < center - radius):
            return ()
        if self.surface is None or len(self.surface) != len(self.xyz):
            ids = np.empty(len(self.mesh.loops), np.int32)
            self.mesh.loops.foreach_get("vertex_index", ids)
            self.surface = np.zeros(len(self.xyz), bool)
            self.surface[ids] = True
        mask = self.surface.copy()
        for axis, c in zip(self.xyz.T, center):
            mask &= np.abs(axis - c) <= radius
        ids = np.flatnonzero(mask)
        delta = self.xyz[ids] - center
        ids = ids[np.einsum("ij,ij->i", delta, delta) <= radius**2]
        return ids[np.argsort(self.xyz[ids, 2], kind="stable")]

    def _native(self):
        if self.native is None:
            self.native = self.bvh.FromObject(self.obj, self.graph)
        return self.native

    def triangles(self):
        if self.tri is None:
            triangles = self.mesh.loop_triangles
            self.tri = np.empty((len(triangles), 3), dtype=np.int32)
            triangles.foreach_get("vertices", self.tri.ravel())
        return self.tri

    def _full(self):
        if self.full is None:
            self.full = self.bvh.FromPolygons(self.xyz.tolist(), self.triangles().tolist(), all_triangles=True)
        return self.full

    def _selected(self, faces, track_materials):
        if self.full is not None or len(faces) * 4 >= len(self.mesh.polygons):
            return self._full(), None
        triangle_ids = [] if track_materials else None
        tri = _face_triangles(self.mesh, faces, triangle_ids)
        if tri is None:
            return self._full(), None
        ids, indices = np.unique(tri.ravel(), return_inverse=True)
        tree = self.bvh.FromPolygons(
            self.xyz[ids].tolist(), indices.reshape(-1, 3).tolist(), all_triangles=True
        )
        return tree, triangle_ids

    def count(self, other, collect=None):
        if not self.mesh.polygons or not other.mesh.polygons:
            return 0
        if np.any(self.lo > other.hi) or np.any(other.lo > self.hi):
            return 0
        # FromObject は物体固有の座標で面の組を返します。処理は座標変換が恒等のときだけ候補に使います。
        left = right = None
        if self.identity and other.identity:
            try:
                left, right = self._native(), other._native()
            except (RuntimeError, ValueError):
                left = right = None
        native = left is not None and right is not None
        if not native:
            left, right = self._full(), other._full()
        pairs = left.overlap(right)
        if not pairs:
            return 0
        # 両方が三角形だけでできている場合、面の組は三角形の組と一対一に対応します。
        left_ids = right_ids = None
        if native and any(len(part.mesh.loop_triangles) != len(part.mesh.polygons) for part in (self, other)):
            left, left_ids = self._selected({a for a, _ in pairs}, collect is not None)
            right, right_ids = other._selected({b for _, b in pairs}, collect is not None)
            pairs = left.overlap(right)
        if collect and pairs:
            collect(self, other, pairs, left_ids, right_ids)
        return len(pairs)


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


def _leg_distance(points, chain):
    """処理は各頂点から、腿とすねを表す二つの線分までの最短距離を測ります。"""
    start, delta = chain[:-1], np.diff(chain, axis=0)
    offset = points[..., None, :] - start
    squared = np.sum(delta * delta, axis=1)
    dot = np.sum(offset * delta, axis=-1)
    t = np.divide(dot, squared, out=np.zeros_like(dot, dtype=float), where=squared > 0)
    return np.linalg.norm(offset - delta * t.clip(0, 1)[..., None], axis=-1).min(axis=-1)


def _knee_setup(rig, profile, objects):
    """処理は脚長から探索半径を求め、頂点の変形に関係する骨を左右に分けます。"""
    roles = profile["roles"]
    chains = {s: [roles[s + "_" + k] for k in ("thigh", "shin", "foot")] for s in "lr"}
    lengths = []
    sides = {}
    for side, names in chains.items():
        points = [profile["bones"][name]["head"] for name in names]
        lengths.append(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        # 足首より下の骨に追従する靴が膝の近くに来ても、処理は靴を膝として扱いません。
        for name, label in zip(names, (side, side, "other")):
            sides[name] = label
            for child in rig.data.bones[name].children_recursive:
                sides[child.name] = label
    deform = {b.name: sides.get(b.name, "other") for b in rig.data.bones if b.use_deform}
    bindings = {}
    for name, obj in objects.items():
        groups = {g.index: deform[g.name] for g in obj.vertex_groups if g.name in deform}
        parent = None
        if obj.parent == rig and obj.parent_type == "BONE":
            parent = sides.get(obj.parent_bone, "other")
        bindings[name] = groups, parent
    return chains, float(np.mean(lengths) * 0.12), bindings


def _knee_vertex(geo, objects, bindings, chains, side, radius, floor, frame, hold):
    """処理は変形後の膝の近くで、指定した脚に属すると推定できる最低の頂点を選びます。"""
    center = chains[side][1]
    other = "r" if side == "l" else "l"
    flags = set()
    row = {
        "frame": frame,
        "hold": hold,
        "center_height": float(center[2] - floor),
        "height": None,
        "object": None,
        "vertex": None,
        "method": "none",
        "candidates": 0,
    }
    for name in objects:
        part = geo[name]
        groups, parent = bindings[name]
        ids = part.nearby(center, radius)
        row["candidates"] += len(ids)
        nearer = None
        for order, i in enumerate(ids):
            point = part.xyz[i]
            height = float(point[2] - floor)
            if row["height"] is not None and height >= row["height"]:
                break
            # 処理は低い候補から順にウェイトを調べ、採用後は同じ物体の上方の候補を省きます。
            total = 0.0
            if groups:
                weights = {"l": 0.0, "r": 0.0, "other": 0.0}
                for item in part.mesh.vertices[int(i)].groups:
                    if item.group in groups:
                        weights[groups[item.group]] += item.weight
                total = sum(weights.values())
            if total:
                if weights[side] <= total * 0.5:
                    flags.add("other_leg" if weights[other] > total * 0.5 else "other_weights")
                    continue
                method = "weight"
            elif parent:
                if parent != side:
                    flags.add("other_leg" if parent == other else "other_weights")
                    continue
                method = "bone"
            else:
                # 最初の候補を距離で除外した場合だけ、処理は残りの候補の距離をまとめて計算します。
                if nearer is None and _leg_distance(point, chains[side]) >= _leg_distance(
                    point, chains[other]
                ):
                    points = part.xyz[ids]
                    nearer = _leg_distance(points, chains[side]) < _leg_distance(points, chains[other])
                if nearer is not None and not nearer[order]:
                    flags.add("other_leg")
                    continue
                method = "geometry"
            row.update(height=height, object=name, vertex=int(i), method=method)
            break
    if row["height"] is None:
        flags.add("missing")
    else:
        point = geo[row["object"]].xyz[row["vertex"]]
        if row["method"] == "geometry":
            flags.add("geometry")
        if np.linalg.norm(point - center) >= 0.9 * radius:
            flags.add("edge")
        if row["candidates"] < 3:
            flags.add("sparse")
        if _leg_distance(point, chains[side]) >= _leg_distance(point, chains[other]):
            flags.add("overlap")
    row["flags"] = sorted(flags)
    return row


_KNEE_WARNINGS = {
    "missing": "検査処理が膝の候補を得られなかった時刻があります。担当者は膝を覆う物体を確認してください。",
    "geometry": "検査処理は骨との距離だけで左右を推定した頂点を含めました。担当者は脚の交差や衣装を確認してください。",
    "other_leg": "検査処理は反対の脚に近いか反対の脚の影響が強い候補を除きました。",
    "other_weights": "検査処理は指定した脚の影響が過半を占めない候補を除きました。",
    "overlap": "採用した頂点の近くに反対の脚があります。担当者は左右の割り当てを確認してください。",
    "edge": "最低の頂点が探索範囲の外縁にあります。担当者はすねや腿の位置も確認してください。",
    "sparse": "探索範囲には面を構成する頂点が三つ未満しかありません。担当者は面の形を確認してください。",
}


def _knee_summary(trace, radius):
    valid = [r for r in trace if r["height"] is not None]
    held = [r for r in valid if r["hold"]]
    flags = {flag for row in trace for flag in row["flags"]}
    warnings = [
        "膝に近い頂点には衣装や反対の脚が混じる場合があります。担当者は対象の物体と姿勢を確認してください。"
    ]
    warnings.extend(text for k, text in _KNEE_WARNINGS.items() if k in flags)
    result = {
        "status": "unavailable" if not valid else "ok" if len(valid) == len(trace) else "partial",
        "samples": len(valid),
        "hold_samples": len(held),
        "hold_tested": sum(r["hold"] for r in trace),
        "radius": radius,
        "trace": trace,
        "warnings": warnings,
    }
    for prefix, rows, op in (("min", valid, min), ("min_hold", held, min), ("max_hold", held, max)):
        extremum = op(rows, key=lambda r: r["height"], default={})
        result[prefix + "_height"] = extremum.get("height")
        result[prefix + "_frame"] = extremum.get("frame")
    return result


def audit(rig, motion, options, bound, regions, progress=None, *, camera=None):
    """処理は部品の交差と靴底や膝の最低点を調べ、元の表示とフレームを復元します。"""
    import bpy
    from mathutils.bvhtree import BVHTree

    scene = bpy.context.scene
    parts = options.get("parts", {})
    groups = {label: regions.objects(spec) for label, spec in parts.items()}
    soles = options.get("soles", {})
    knees = options.get("knees", {})
    frames = options["frames"]
    names = {x for collection in [*groups.values(), *soles.values(), *knees.values()] for x in collection}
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
    knee_traces = {side: [] for side in knees}
    result = {"samples": len(frames), "tested_frames": frames, "intersections": hits, "soles": {}}
    used = {label: parts[label] for row in hits for label in row["pair"]}
    if camera is not None:
        result["contact_camera"] = camera.info
        for hit in hits:
            hit["contact_view"] = []
    outlines = set(options.get("outline_materials", []))
    if outlines:
        unmatched = outlines.copy()
        result["outline_materials"] = sorted(outlines)
        for hit in hits:
            hit["by_material"] = {
                key: {"frames": [], "triangle_pairs": 0} for key in ("surface", "outline", "unknown")
            }
    masks = regions.summaries(used)
    if masks:
        result["regions"] = masks
        selection = regions.Selection(rig, motion["rig"], used)
    if not hits and not soles and not knees:
        return result
    stable_faces = {}
    if knees:
        selected = {name: inputs[name] for names_for_side in knees.values() for name in names_for_side}
        bones, radius, bindings = _knee_setup(rig, motion["rig"], selected)
        # 骨格変形だけの場合、処理は各面に属する頂点の一覧を左右と全フレームで共有できます。
        # 処理は面の分割や生成を伴う可能性がある物体では各フレームで一覧を作り直します。
        stable_faces = {
            n: None for n, obj in selected.items() if all(m.type == "ARMATURE" for m in obj.modifiers)
        }
        beat = np.asarray(motion["beat"])
        holds = {s: np.zeros(len(beat), bool) for s in knees}
        for row in motion.get("plan", {}).get("kneels", []):
            if row["side"] in knees:
                a = row["beat"]
                start, end = np.searchsorted(beat, [a - 1e-7, a + row.get("hold", 1.0) + 1e-7])
                holds[row["side"]][start:end] = True
    with ExitStack() as restore:
        restore.callback(scene.frame_set, scene.frame_current, subframe=scene.frame_subframe)
        if options.get("isolate_parts"):
            result["isolated_meshes"] = _hide_others(scene, names, restore)
            result["warnings"] = [_ISOLATED]
        required = {obj for h in hits for group in h["pair"] for obj in groups[group]}
        material_objects = required.copy() if outlines or camera is not None else set()
        required.update(obj for objects in soles.values() for obj in objects)
        needed = required | {obj for objects in knees.values() for obj in objects}
        for index,f in enumerate(frames,1):
            scene.frame_set(f)
            graph = bpy.context.evaluated_depsgraph_get()
            # 膝にだけ指定した衣装が一時的に消える場合、処理はその時刻を測定の欠落として残します。
            geo = {
                name: _Mesh(inputs[name], graph, BVHTree, allow_empty=name not in required,
                            track_materials=name in material_objects) for name in needed
            }
            if outlines and unmatched:
                for name in material_objects:
                    unmatched.difference_update(geo[name].materials)
            if masks:
                regions.partition(selection, geo, masks, f)
            for record in hits:
                first, second = record["pair"]
                empty = [label for label in (first, second) if label in masks and masks[label]["empty_frames"][-1:] == [f]]
                if empty:
                    record.setdefault("untested_frames", []).append(f)
                    continue
                collect = _by_material(outlines, record["by_material"], f) if outlines else None
                if camera is not None:
                    collect = camera.samples(collect)
                count = regions.overlap(geo, used, first, second, collect)
                if count:
                    record["frames"].append(f)
                    record["max_intersecting_triangles"] = max(count, record["max_intersecting_triangles"])
                    if camera is not None:
                        record["contact_view"].append(collect.measure(graph, f, count))
                    if "torso" in record["pair"] and {"l_hand", "r_hand"}.intersection(record["pair"]):
                        gaps = regions.hand_clearance(geo, used, record["pair"], rig.evaluated_get(graph), motion["rig"])
                        if gaps is not None:
                            record.setdefault("directions_cm", []).append([f, *gaps])
            for side, objects in soles.items():
                z = min(float(geo[name].lo[2]) for name in objects)
                traces[side].append(z - motion["rig"]["floor"])
            if knees:
                for name, mask in stable_faces.items():
                    geo[name].surface = mask
                current = rig.evaluated_get(graph)
                chains = {
                    s: np.array([current.matrix_world @ current.pose.bones[n].head for n in chain])
                    for s, chain in bones.items()
                }
                for side, objects in knees.items():
                    knee_traces[side].append(
                        _knee_vertex(
                            geo,
                            objects,
                            bindings,
                            chains,
                            side,
                            radius,
                            motion["rig"]["floor"],
                            f,
                            bool(holds[side][f - 1]),
                        )
                    )
                for name in stable_faces:
                    stable_faces[name] = geo[name].surface
            for part in geo.values():
                part.regions.clear()
            del geo
            if progress:
                progress("surface",index,f)
    for label, item in masks.items():
        missing = len(item["empty_frames"])
        item["status"] = "untested" if missing == len(frames) else "partial" if missing or item["missing"] else "tested"
    for record in hits:
        missed = len(record.get("untested_frames", []))
        record["samples"] = len(frames) - missed
        partial = any(masks[k]["status"] != "tested" for k in record["pair"] if k in masks)
        record["status"] = "untested" if not record["samples"] else "partial" if partial else "tested"
    for side, trace in traces.items():
        result["soles"][side] = _clearance(frames, trace, motion["contact"][side])
    if knees:
        result["knees"] = {s: _knee_summary(trace, radius) for s, trace in knee_traces.items()}
    if outlines:
        result["unmatched_outline_materials"] = sorted(unmatched)
    return result
