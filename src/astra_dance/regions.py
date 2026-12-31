"""検査処理は変形後の頂点をグループと変形用の骨から選び、画角と面の交差を調べます。"""

import math
import numpy as np


def objects(spec):
    return spec["objects"] if isinstance(spec, dict) else spec


def _names(value):
    return isinstance(value, list) and value and all(isinstance(k, str) and k.strip() for k in value)


def validate_parts(parts):
    if not isinstance(parts, dict):
        raise ValueError("担当者は parts に部位名と対象の組を指定してください。")
    for name, spec in parts.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("担当者は空でない部位名を指定してください。")
        if isinstance(spec, list):
            spec = {"objects": spec}
        names = {"objects", "vertex_groups", "dominant_bones", "dominant_roles", "exclude_groups"}
        if (not isinstance(spec, dict) or not spec.get("objects")
                or spec.keys() - names - {"include_children", "include_shared_weights", "min_weight", "exclude_weight"}):
            raise ValueError(f"担当者は部位 {name} に物体名の配列か、objects と頂点の選択条件を指定してください。")
        for k in names & spec.keys():
            if not _names(spec[k]) or len(set(spec[k])) != len(spec[k]):
                raise ValueError(f"担当者は {name} の {k} に重複のない名前の配列を指定してください。")
        for key in ("include_children", "include_shared_weights"):
            if type(spec.get(key, False)) != bool or (
                key in spec and not ("dominant_bones" in spec or "dominant_roles" in spec)
            ):
                raise ValueError(f"担当者は {key} を主要な骨の指定と併用し、真偽値を指定してください。")
        for k in ("min_weight", "exclude_weight"):
            v = spec.get(k, 0)
            if type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f"担当者は {k} に 0 から 1 の重みを指定してください。")
        if ("min_weight" in spec and not spec.keys() & {"vertex_groups", "dominant_bones", "dominant_roles"}
                or "exclude_weight" in spec and "exclude_groups" not in spec):
            raise ValueError("担当者は重みのしきい値と一緒に、対象のグループまたは骨を指定してください。")


def restricted(spec):
    return isinstance(spec, dict) and bool(spec.keys() - {"objects"})


def _indices(spec, groups, deform, descendants, roles):
    requested = set(spec.get("dominant_bones", []))
    missing = set()
    for role in spec.get("dominant_roles", []):
        if role not in roles:
            missing.add(role)
        else:
            requested.add(roles[role])
    missing.update(requested - descendants.keys())
    if spec.get("include_children"):
        requested.update(n for k in list(requested) for n in descendants.get(k, []))
    ids = {name: idx for idx, name in groups}
    allowed = {ids[k] for k in requested & deform if k in ids}
    positive = set(spec.get("vertex_groups", []))
    excluded = set(spec.get("exclude_groups", []))
    missing.update((positive | excluded) - ids.keys())
    return dict(
        positive={ids[k] for k in positive if k in ids} if positive else None,
        allowed=allowed if "dominant_bones" in spec or "dominant_roles" in spec else None,
        shared=spec.get("include_shared_weights", False),
        excluded={ids[k] for k in excluded if k in ids},
        minimum=spec.get("min_weight", 0.0),
        exclude=spec.get("exclude_weight", 0.0),
        missing=sorted(missing),
    )


def _masks(vertices, selectors, bone_indices):
    """処理は領域をまたいで最大の重みが競合する頂点を主要な骨による選択から除きます。"""
    selected = {label: np.zeros(len(vertices), bool) for label in selectors}
    for i, vertex in enumerate(vertices):
        values = [(v.group, v.weight) for v in vertex.groups if v.weight > 0]
        best = 0.0
        leaders = []
        for group, weight in values:
            if group in bone_indices:
                if weight > best:
                    best, leaders = weight, [group]
                elif weight == best:
                    leaders.append(group)
        for label, s in selectors.items():
            if s["allowed"] is not None:
                if not leaders or best < s["minimum"] or leaders[0] not in s["allowed"]:
                    continue
                if len(leaders) > 1 and (not s["shared"] or not s["allowed"].issuperset(leaders)):
                    continue
            if s["positive"] is not None and not any(
                k in s["positive"] and v >= s["minimum"] for k, v in values
            ):
                continue
            if s["excluded"] and any(k in s["excluded"] and v >= s["exclude"] for k, v in values):
                continue
            selected[label][i] = True
    return selected


def _stable(obj):
    # 処理は頂点グループを作り直さない変形だけで重みを再利用します。面の分割は毎回取得します。
    for m in obj.modifiers:
        if m.type == "ARMATURE":
            continue
        if (m.type != "SOLIDIFY" or m.solidify_mode != "EXTRUDE"
                or m.shell_vertex_group or m.rim_vertex_group):
            return False
    return True


class Selection:
    """処理は一つの物体に対する複数の選択条件を一回の走査で評価します。"""

    def __init__(self, rig, profile, parts):
        self.parts = parts
        self.roles = profile.get("roles", {})
        self.deform = {b.name for b in rig.data.bones if b.use_deform}
        self.descendants = {b.name: {c.name for c in b.children_recursive} for b in rig.data.bones}
        self.cache = {}

    def masks(self, part):
        groups = tuple((g.index, g.name) for g in part.obj.vertex_groups)
        name = part.obj.name
        signature = (len(part.xyz), groups)
        if name in self.cache and self.cache[name][0] == signature and _stable(part.obj):
            return self.cache[name][1:]
        rules = {
            label: _indices(spec, groups, self.deform, self.descendants, self.roles)
            for label, spec in self.parts.items() if restricted(spec) and name in objects(spec)
        }
        selected = _masks(part.mesh.vertices, rules, {i for i, k in groups if k in self.deform})
        missing = {label: v["missing"] for label, v in rules.items() if v["missing"]}
        if _stable(part.obj):
            self.cache[name] = signature, selected, missing
        return selected, missing


def suggest(rig, profile, bound):
    """処理は変形に使う骨の階層と元の面を使い、手、前腕、胴を検査できる物体を選びます。"""
    import bpy

    roles = profile["roles"]
    pelvis = rig.data.bones.get(roles["pelvis"])
    neck = rig.data.bones.get(roles.get("neck", roles["head"]))
    trunk = []
    parent = neck.parent
    while parent is not None and parent != pelvis:
        if parent.use_deform:
            trunk.append(parent.name)
        parent = parent.parent
    if parent is None:
        trunk = []
    sides = ["l_hand", "r_hand"]
    forearms = ["l_forearm", "r_forearm"]
    rules = {k: dict(dominant_roles=[k], include_children=True) for k in sides}
    # 前腕を動かす骨の子には手も入るので、処理は前腕の候補から子の骨を除きます。
    rules.update({k: dict(dominant_roles=[k], include_children=False) for k in forearms if k in roles})
    if trunk:
        rules["torso"] = dict(dominant_bones=trunk, include_shared_weights=True)
    selection = Selection(rig, profile, {})
    inventory, candidates = [], {name: [] for name in rules}
    skipped = 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render or not bound(obj, rig):
            continue
        groups = [(g.index, g.name) for g in obj.vertex_groups]
        selectors = {k: _indices(spec, groups, selection.deform, selection.descendants, roles)
                     for k, spec in rules.items()}
        selectors = {k: rule for k, rule in selectors.items() if rule["allowed"]}
        if not selectors:
            skipped += 1
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        tri = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri.ravel())
        masks = _masks(mesh.vertices, selectors, {i for i, k in groups if k in selection.deform})
        counts = {k: int(np.all(mask[tri], axis=1).sum()) for k, mask in masks.items()}
        for label, count in counts.items():
            if count:
                candidates[label].append(obj.name)
        inventory.append(dict(object=obj.name, triangles=counts))
    parts = {k: dict(objects=sorted(names), **rules[k]) for k, names in candidates.items() if names}
    if all(side in parts for side in sides):
        parts["hands"] = dict(objects=sorted(set(candidates["l_hand"] + candidates["r_hand"])),
                              dominant_roles=sides, include_children=True)
    pairs = []
    if "torso" in parts:
        pairs.extend([[side, "torso"] for side in sides if side in parts])
    if "hands" in parts:
        pairs.append(sides)
    if "torso" in parts:
        pairs.extend([[arm, "torso"] for arm in forearms if arm in parts])
    if all(arm in parts for arm in forearms):
        pairs.append(forearms)
    # 処理は同じ腕の境目を避け、片手が反対の袖を通る組を調べます。
    pairs.extend([[hand, arm] for hand, arm in zip(sides, reversed(forearms)) if hand in parts and arm in parts])
    return dict(schema="astra.regions/1", parts=parts, pairs=pairs, inventory=inventory,
                missing=[key for key in [*sides, "torso", *forearms] if key not in parts], other_meshes=skipped,
                note="処理は変形前の三角形と骨の重みから手と前腕、胴の候補を選びました。担当者は手袋、袖、ひねりを分担する骨、胸元の除外範囲を確認してください。処理は衣装の種類を判別しません。")


class Surface:
    """処理は三頂点をすべて含む三角形を選び、同じ物体の接合部で隣り合う面を数えません。"""

    def __init__(self, part, mask):
        self.part = part
        tri = part.triangles()
        self.triangle_ids = None
        if mask is not None:
            keep = mask[tri].all(axis=1)
            if part.materials is not None:
                self.triangle_ids = np.flatnonzero(keep)
            tri = tri[keep]
        self.tri = tri
        self.tree = None
        if len(tri):
            # 処理は三角形同士で共有する頂点を一度だけ抽出し、番号の昇順で探索にも利用します。
            used = np.zeros(len(part.xyz), bool)
            used[tri] = True
            self.ids = np.flatnonzero(used)
            points = part.xyz[self.ids]
            self.lo = np.array([axis.min() for axis in points.T])
            self.hi = np.array([axis.max() for axis in points.T])

    def bvh(self):
        if self.tree is None:
            local = np.empty(len(self.part.xyz), np.int32)
            local[self.ids] = np.arange(len(self.ids), dtype=np.int32)
            self.tree = self.part.bvh.FromPolygons(
                self.part.xyz[self.ids].tolist(), local[self.tri].tolist(), all_triangles=True
            )
        return self.tree

    def count(self, other, collect=None):
        if (not len(self.tri) or not len(other.tri) or np.any(self.lo > other.hi)
                or np.any(other.lo > self.hi)):
            return 0
        pairs = self.bvh().overlap(other.bvh())
        if self.part is other.part:
            separate = ((i, j) for i, j in pairs if not set(self.tri[i]).intersection(other.tri[j]))
            if collect is None:
                return sum(1 for _ in separate)
            pairs = list(separate)
        if collect and pairs:
            collect(self.part, other.part, pairs, self.triangle_ids, other.triangle_ids)
        return len(pairs)


def summaries(parts):
    return {k: {"objects": objects(v), "selection": v, "empty_frames": [], "min_triangles": None,
                "max_triangles": 0, "missing": {}} for k, v in parts.items() if restricted(v)}


def partition(selection, geo, summaries, frame):
    prepared = {}
    for label, spec in selection.parts.items():
        if not restricted(spec):
            continue
        total = 0
        record = summaries[label]
        for name in objects(spec):
            if name not in geo:
                continue
            if name not in prepared:
                prepared[name] = selection.masks(geo[name])
            masks, missing = prepared[name]
            if label in missing:
                record["missing"][name] = sorted(set(record["missing"].get(name, [])) | set(missing[label]))
            surface = Surface(geo[name], masks[label])
            geo[name].regions[label] = surface
            total += len(surface.tri)
        if not total:
            record["empty_frames"].append(frame)
        record["max_triangles"] = max(total, record["max_triangles"])
        if record["min_triangles"] is None or total < record["min_triangles"]:
            record["min_triangles"] = total


def overlap(geo, groups, first, second, collect=None):
    count = 0
    for a in objects(groups[first]):
        for b in objects(groups[second]):
            left, right = geo[a], geo[b]
            if first not in left.regions and second not in right.regions:
                count += left.count(right, collect)
                continue
            # 処理は物体全体の境界と選択済みの部位の境界を比べ、重なる場合に三角形を取得します。
            if first not in left.regions or second not in right.regions:
                lhs = left.regions.get(first, left)
                rhs = right.regions.get(second, right)
                if (lhs is not left and not len(lhs.tri)) or (rhs is not right and not len(rhs.tri)):
                    continue
                if np.any(lhs.lo > rhs.hi) or np.any(rhs.lo > lhs.hi):
                    continue
            if first not in left.regions:
                left.regions[first] = Surface(left, None)
            if second not in right.regions:
                right.regions[second] = Surface(right, None)
            count += left.regions[first].count(right.regions[second], collect)
    return count


def hand_clearance(geo, groups, pair, rig, profile):
    """処理は手と同じ高さにある胴の面を選び、手を離すための移動量を肩に対する各方向で見積もります。"""
    if "torso" not in pair:
        return None
    hand = next((name for name in pair if name in ("l_hand", "r_hand")), None)
    if hand is None:
        return None
    arm = profile.get("roles", {}).get(hand[0] + "_upper_arm")
    parent = profile.get("bones", {}).get(arm, {}).get("parent")
    if not parent or parent not in rig.pose.bones:
        return None
    posed = (rig.matrix_world @ rig.pose.bones[parent].matrix).to_quaternion()
    delta = np.array(posed.to_matrix()) @ np.asarray(profile["bones"][parent]["axes"]).T
    front = np.asarray(profile["front"])
    up = np.array([0., 0., 1.])
    lateral = np.cross(up, front) * (1. if hand == "l_hand" else -1.)
    axes = delta @ np.column_stack([lateral, front, up])

    def vertices(label, z_range=None):
        chunks = []
        for name in objects(groups[label]):
            part = geo[name]
            region = part.regions.get(label)
            tri = region.tri if region is not None else part.triangles()
            points = part.xyz @ axes
            if z_range is not None:
                heights = points[tri, 2]
                tri = tri[(heights.max(axis=1) >= z_range[0]) & (heights.min(axis=1) <= z_range[1])]
            if len(tri):
                chunks.append(points[np.unique(tri)])
        return np.concatenate(chunks) if chunks else None

    palm = vertices(hand)
    if palm is None:
        return None
    torso = vertices("torso", (palm[:, 2].min(), palm[:, 2].max()))
    if torso is None:
        return None
    # 処理は前から外を通って後ろに向かう半円を調べます。手が胴を横切る内向きの補正は提案しません。
    radians = np.linspace(0., np.pi, 9)
    rays = np.stack([np.sin(radians), np.cos(radians)])
    distance = (torso[:, :2] @ rays).max(axis=0) - (palm[:, :2] @ rays).min(axis=0)
    return np.round(np.maximum(0., distance) * profile.get("unit_scale", 1.) * 100., 5).tolist()


def path_estimate(clearances):
    """処理は同じ腕の区間全体で使える九方向のうち、必要な距離が最も短い方向を選びます。"""
    data = np.asarray(clearances, dtype=float)
    if data.ndim != 2 or data.shape[1] != 9 or not len(data) or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("検査記録に方向別の距離がありません。担当者は手と胴を再検査してください。")
    distances = data.max(axis=0)
    axis = int(np.argmin(distances))
    # 処理は腕の変形で手と胴の境界が動くことを考慮し、推定した距離に 2 mm を加えます。
    distance = distances[axis] + .2
    angle = np.pi * axis / 8
    offset = np.round(np.asarray([math.sin(angle), math.cos(angle), 0.]) * distance, 4)
    return dict(offset_cm=offset.tolist(), distances_cm=distances.tolist(), method="projected_surfaces",
                buffer_cm=.2, axis=axis)
