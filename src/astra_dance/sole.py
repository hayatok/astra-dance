"""検査処理は基準姿勢で左右の足裏の候補を選び、変形後も同じ頂点を追跡します。"""

from __future__ import annotations

import numbers

import numpy as np

_SIDES = ("l", "r")
_LABEL = {"l": "左足", "r": "右足"}
_REBUILD = {"NODES", "REMESH", "BUILD", "EXPLODE", "BOOLEAN", "DECIMATE", "VOLUME_TO_MESH"}


def _schedule(frames, contact):
    """処理は標本から抜けた接地開始時刻も変位の基準として使います。"""
    mask = np.asarray(contact, dtype=bool)
    onset = mask & ~np.r_[False, mask[:-1]]
    start = np.maximum.accumulate(np.where(onset, np.arange(1, len(mask) + 1), 0))
    return {f: int(start[f - 1]) if mask[f - 1] else 0 for f in frames}


def _empty(schedule, message):
    return {
        "status": "unavailable",
        "message": message,
        "confidence": "none",
        "reasons": [message],
        "objects": [],
        "vertices": 0,
        "samples": len(schedule),
        "contact_samples": sum(bool(v) for v in schedule.values()),
        "min_height": None,
        "min_frame": None,
        "max_abs_contact_height": None,
        "max_abs_contact_frame": None,
        "contact_height": None,
        "max_horizontal_drift": None,
        "max_horizontal_frame": None,
        "anchor_frame": None,
        "trace": [],
    }


def _feet(profile):
    result = {}
    for side in _SIDES:
        roles, bones = profile["roles"], profile["bones"]
        name = roles.get(side + "_foot")
        if name not in bones:
            result[side] = None
            continue
        ankle = np.asarray(bones[name]["head"], dtype=float)
        toe = roles.get(side + "_toe")
        if toe not in bones:
            toe = None
        forward = np.asarray(bones[toe]["head"])[:2] - ankle[:2] if toe else np.zeros(2)
        if np.linalg.norm(forward) < 0.01 * profile["height"]:
            forward = np.asarray(profile["front"], dtype=float)[:2]
        forward = forward / np.linalg.norm(forward)
        linked = {name}
        if toe:
            linked.add(toe)
        while True:
            more = {k for k, b in bones.items() if b["parent"] in linked} - linked
            if not more:
                break
            linked.update(more)
        result[side] = (ankle, forward, linked, roles.get(side + "_shin"))
    return result


def _near(xyz, foot, height):
    if foot is None:
        return np.zeros(len(xyz), dtype=bool), np.full(len(xyz), np.inf)
    ankle, forward = foot[:2]
    delta = (xyz - ankle) / height
    along = delta[:, 0] * forward[0] + delta[:, 1] * forward[1]
    across = delta[:, 1] * forward[0] - delta[:, 0] * forward[1]
    inside = (
        (along >= -0.09)
        & (along <= 0.18)
        & (abs(across) <= 0.075)
        & (delta[:, 2] >= -0.14)
        & (delta[:, 2] <= 0.005)
    )
    return inside, (along - 0.035) ** 2 + across**2


def _classify(inside, distance, weights, total):
    """処理は足とすねの影響を左右で分けます。影響が不明な場合だけ位置を使います。"""
    leg = weights.sum(axis=2)
    known = total > 0.0
    supported = (leg > total[:, None] * 0.5) & (weights[:, :, 0] >= total[:, None] * 0.1) & known[:, None]
    closest = distance < distance[:, ::-1]
    fallback = (~known[:, None]) & (~inside[:, ::-1] | closest)
    return inside & (supported | fallback)


def _affects(obj, rig):
    if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
        return False
    if obj.parent == rig and obj.parent_type == "BONE":
        return True
    return any(
        m.type == "ARMATURE" and m.object == rig and m.show_viewport and m.show_render for m in obj.modifiers
    )


def _weights(obj, ids, rig, feet):
    # 数値は足首とその子、すね、その他のボーンに対する頂点グループの重みです。
    labels = {name: (j, 0) for j, s in enumerate(_SIDES) if feet[s] for name in feet[s][2]}
    labels.update({feet[s][3]: (j, 1) for j, s in enumerate(_SIDES) if feet[s] and feet[s][3]})
    out = np.zeros((len(ids), 2, 2))
    total = np.zeros(len(ids))
    if obj.parent and obj.parent.original == rig and obj.parent_type == "BONE":
        total[:] = 1.0
        if obj.parent_bone in labels:
            j, col = labels[obj.parent_bone]
            out[:, j, col] = 1.0
        return out, total
    deform = {b.name for b in rig.data.bones if b.use_deform}
    groups = {g.index: labels.get(g.name) for g in obj.vertex_groups if g.name in deform}
    for row, index in enumerate(ids):
        for member in obj.data.vertices[int(index)].groups:
            if member.group not in groups or member.weight <= 0:
                continue
            total[row] += member.weight
            dest = groups[member.group]
            if dest is not None:
                out[row, dest[0], dest[1]] += member.weight
    return out, total


def _topology(obj):
    mesh = obj.data
    modifiers = {m.type for m in obj.modifiers if m.show_viewport}
    # 単純な骨格変形では頂点の順序が変わりません。別の加工がある場合は辺の対応も検査します。
    edges = None
    if modifiers - {"ARMATURE"}:
        indices = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", indices)
        edges = hash(indices.tobytes())
    return len(mesh.vertices), len(mesh.edges), len(mesh.polygons), edges, bool(modifiers & _REBUILD)


def _points(obj, ids=None):
    mesh = obj.data
    buf = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    positions = mesh.attributes.get("position") if getattr(mesh, "attributes", None) is not None else None
    if positions is not None and len(positions.data)==len(mesh.vertices):
        positions.data.foreach_get("vector",buf)
    else:
        mesh.vertices.foreach_get("co", buf)
    xyz = buf.reshape(-1, 3)
    if ids is not None:
        xyz = xyz[ids]
    world = np.asarray(obj.matrix_world)
    return xyz @ world[:3, :3].T + world[:3, 3]


def _discover(scene, graph, rig, profile):
    feet = _feet(profile)
    rows = {s: [] for s in _SIDES}
    topology = {}
    for obj in scene.objects:
        if not _affects(obj, rig) or obj.name not in graph.view_layer.objects:
            continue
        current = obj.evaluated_get(graph)
        if not current.data.vertices or not current.data.polygons:
            continue
        xyz = _points(current)
        nearby = [_near(xyz, feet[s], profile["height"]) for s in _SIDES]
        inside = np.column_stack([v[0] for v in nearby])
        ids = np.flatnonzero(inside.any(axis=1))
        if not len(ids):
            continue
        distance = np.column_stack([v[1][ids] for v in nearby])
        weights, total = _weights(current, ids, rig, feet)
        accepted = _classify(inside[ids], distance, weights, total)
        if not accepted.any():
            continue
        topology[obj.name] = _topology(current)
        for j, s in enumerate(_SIDES):
            for i in np.flatnonzero(accepted[:, j]):
                index = int(ids[i])
                shin = float(weights[i, j, 1] / total[i]) if total[i] > 0.0 else None
                rows[s].append((obj.name, index, xyz[index], shin))
    return rows, topology, feet


def _select(rows, foot, h, floor):
    weighted = [v for v in rows if v[3] is not None]
    candidates = weighted or rows
    if not candidates:
        return [], {}
    bottom = min(v[2][2] for v in candidates)
    points = [v for v in candidates if v[2][2] <= bottom + 0.005 * h]
    xy = np.stack([v[2][:2] for v in points])
    axis = foot[1]
    length = float(np.ptp(xy @ axis))
    width = float(np.ptp(xy @ [-axis[1], axis[0]]))
    objects = sorted({v[0] for v in points})
    score = "high"
    reasons = []
    shin = max(v[3] for v in points) if weighted else None
    if weighted:
        reasons.append("検査処理は足首付近の位置と、対応する足の骨の影響を照合しました。")
        if shin >= 0.5:
            score = "medium"
            reasons.append(
                "すねの骨が半分以上の影響を与える頂点があります。担当者は靴の変形を確認してください。"
            )
    else:
        score = "low"
        reasons.append("検査処理は骨の影響を確認できず、基準姿勢の位置だけで左右を判定しました。")
    if len(objects) > 1:
        if score == "high":
            score = "medium"
        reasons.append(
            "検査処理は複数の物体から頂点を選びました。担当者は衣装や靴の内側の足が含まれるかを確認してください。"
        )
    if len(points) < 3 or length < 0.04 * h or width < 0.01 * h:
        score = "low"
        reasons.append("選んだ頂点の範囲が狭いため、検査処理は足裏全体を捉えていない可能性があります。")
    if abs(bottom - floor) > 0.03 * h:
        score = "low"
        reasons.append("基準姿勢の最低点と床が離れています。担当者は床の高さと足の対応を確認してください。")
    return sorted((v[0], v[1]) for v in points), {
        "vertices": len(points),
        "objects": objects,
        "confidence": score,
        "reasons": reasons,
        "max_shin_weight": shin,
        "rest_height": float(bottom - floor),
    }


class _Track:
    """検査処理は一つの接地区間の基準位置と最大値だけを保持します。"""

    def __init__(self, schedule, ids, info, floor):
        self.schedule = schedule
        self.anchors = set(schedule.values()) - {0}
        self.ids = ids
        self.floor = floor
        self.data = {**_empty(schedule, ""), **info, "status": "ok"}
        self.data["extra_anchors"] = len(self.anchors - schedule.keys())
        self.anchor = None

    def vertex(self, index):
        name, idx = self.ids[index]
        return {"object": name, "index": int(idx)}

    def add(self, frame, xyz):
        if frame in self.anchors:
            self.anchor = xyz[:, :2].copy()
        if frame not in self.schedule:
            return
        row = self.data
        low = int(np.argmin(xyz[:, 2]))
        height = float(xyz[low, 2] - self.floor)
        if row["min_height"] is None or height < row["min_height"]:
            row.update(min_height=height, min_frame=frame, min_vertex=self.vertex(low))
        start = self.schedule[frame]
        sample = {"frame": frame, "height": height, "anchor": start or None}
        row["trace"].append(sample)
        if not start:
            return
        offset = xyz[:, :2] - self.anchor
        common = np.median(offset, axis=0)
        residual = np.linalg.norm(offset - common, axis=1)
        sample.update(
            xy=common.tolist(),
            drift=float(np.linalg.norm(common)),
            residual=float(residual.max()),
            residual_p90=float(np.quantile(residual, 0.90)),
        )
        if row["max_abs_contact_height"] is None or abs(height) > row["max_abs_contact_height"]:
            row.update(
                max_abs_contact_height=abs(height),
                max_abs_contact_frame=frame,
                contact_height=height,
                contact_vertex=self.vertex(low),
            )
        if frame == start:
            return
        d = np.linalg.norm(offset, axis=1)
        idx = int(np.argmax(d))
        if row["max_horizontal_drift"] is None or d[idx] > row["max_horizontal_drift"]:
            row.update(
                max_horizontal_drift=float(d[idx]),
                max_horizontal_frame=frame,
                anchor_frame=start,
                drift_vertex=self.vertex(idx),
            )

    def result(self, side):
        row = self.data
        if not row["contact_samples"]:
            row.update(
                status="no_contact",
                message=f"対象フレームには{_LABEL[side]}の接地指示がありません。担当者は接地する区間を追加してください。",
            )
        elif row["max_horizontal_drift"] is None:
            row["message"] = (
                f"検査処理は{_LABEL[side]}の接地開始だけを観測しました。担当者は同じ接地区間の後続フレームも指定してください。"
            )
        else:
            row["message"] = (
                f"検査処理は{_LABEL[side]}の同じ頂点を追跡し、接地開始時からの水平変位を計測しました。"
            )
        return row


def measure_soles(rig, motion, frames):
    """処理は 1 から数えたフレームを受け取り、足裏の高さと変位を Blender の世界座標の単位で返します。"""
    import bpy

    n = motion["frames"]
    profile = motion["rig"]
    frames = list(frames)
    if (
        not frames
        or any(isinstance(f, bool) or not isinstance(f, numbers.Integral) or not 1 <= f <= n for f in frames)
        or frames != sorted(set(frames))
    ):
        raise ValueError("担当者は動作内のフレームを 1 から数え、重複を除いて昇順に指定してください。")
    frames = [int(v) for v in frames]
    contact = motion["contact"]
    if any(np.shape(contact.get(s)) != (n,) or not np.isin(contact[s], [0, 1]).all() for s in _SIDES):
        raise ValueError("担当者は左右の接地指示が全フレームにある動作を指定してください。")
    # 足を傾ける区間では靴底の全面を固定しないため、水平移動の基準を平らな接地に限ります。
    schedules = {s: _schedule(frames, np.asarray(contact[s],bool)&
                    (np.asarray(motion.get("pivot",{}).get(s,0))==0)) for s in _SIDES}
    scene = bpy.context.scene
    old_frame, sub = scene.frame_current, scene.frame_subframe
    old_pose = rig.data.pose_position
    answer = {}
    tracks = {}
    try:
        # 検査処理は呼び出し前の表示時刻に依存しないよう、最初の時刻で基準姿勢を調べます。
        scene.frame_set(1)
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()
        rows, topology, feet = _discover(scene, bpy.context.evaluated_depsgraph_get(), rig, profile)
        rig.data.pose_position = "POSE"
        bpy.context.view_layer.update()
        floor = float(profile["floor"])
        for s in _SIDES:
            ids, info = _select(rows[s], feet[s], profile["height"], floor)
            if not ids:
                answer[s] = _empty(
                    schedules[s],
                    f"検査処理は{_LABEL[s]}の足裏付近に追跡できる頂点を見つけられません。担当者は足の対応、表示設定、ウェイトを確認してください。",
                )
            elif any(topology[k][-1] for k in info["objects"]):
                answer[s] = _empty(
                    schedules[s],
                    f"{_LABEL[s]}の頂点番号が再構成される可能性があります。担当者は頂点の対応が変わらない作業用モデルで検査してください。",
                )
            else:
                tracks[s] = _Track(schedules[s], ids, info, floor)
        schedule = set(frames).union(*(t.anchors for t in tracks.values()))
        objects = {name for track in tracks.values() for name, _ in track.ids}
        # 検査処理は一つの物体が両足を含む場合も、各時刻に一度だけ座標を読み取ります。
        selected = {
            name: np.array(sorted({i for t in tracks.values() for k, i in t.ids if k == name}))
            for name in objects
        }
        slices = {
            s: {
                k: np.searchsorted(selected[k], [i for name, i in t.ids if name == k])
                for k in t.data["objects"]
            }
            for s, t in tracks.items()
        }
        for f in sorted(schedule):
            if not tracks:
                break
            scene.frame_set(f)
            graph = bpy.context.evaluated_depsgraph_get()
            positions = {}
            for name, indices in selected.items():
                obj = scene.objects.get(name)
                if obj is None:
                    continue
                current = obj.evaluated_get(graph)
                if _topology(current) != topology[name]:
                    continue
                values = _points(current, indices)
                if np.isfinite(values).all():
                    positions[name] = values
            for s, t in list(tracks.items()):
                if f not in t.schedule and f not in t.anchors:
                    continue
                if slices[s].keys() - positions.keys():
                    answer[s] = _empty(
                        schedules[s],
                        f"検査処理は {f} フレーム目で{_LABEL[s]}の頂点の対応を確認できません。担当者は頂点数や辺の変更、不正な座標を調べてください。",
                    )
                    del tracks[s]
                    continue
                t.add(f, np.concatenate([positions[k][ids] for k, ids in slices[s].items()]))
        answer.update({s: t.result(s) for s, t in tracks.items()})
        return answer
    finally:
        rig.data.pose_position = old_pose
        scene.frame_set(old_frame, subframe=sub)
        bpy.context.view_layer.update()


def sample_soles(rig, profile):
    """解析器は足裏の候補点で線形のスキニングを再計算できる条件を調べます。"""
    import bpy

    scene=bpy.context.scene
    old=rig.data.pose_position
    active=scene.frame_current,scene.frame_subframe
    result={}
    try:
        scene.frame_set(1)
        rig.data.pose_position="REST"
        bpy.context.view_layer.update()
        graph=bpy.context.evaluated_depsgraph_get()
        rows,_,feet=_discover(scene,graph,rig,profile)
        for j,s in enumerate(_SIDES):
            ids,info=_select(rows[s],feet[s],profile["height"],profile["floor"])
            issue=None
            side=_LABEL[s]
            samples=[]
            if not ids or info["confidence"]=="low":
                issue=f"解析器は{side}の足裏を十分な確度で選べません。担当者は靴の形と床の高さを確認してください。"
            elif not info["max_shin_weight"] or info["max_shin_weight"]<.005:
                result[s]={"status":"rigid","objects":info["objects"],"vertices":len(ids)}
                points=np.vstack([_points(scene.objects[name].evaluated_get(graph),
                                       np.array([i for obj,i in ids if obj==name],int))
                               for name in info["objects"]])
                fore=(points-feet[s][0])@np.asarray(profile["front"])
                z=points[:,2]-profile["floor"]
                # 解析処理は、傾けた靴で最も低くなる点から床上の回転中心を近似します。
                for key,sign in [("toe_lever",1),("heel_lever",-1)]:
                    arm=(sign*fore-z/np.tan(np.deg2rad(18.))).max()
                    if 0.<arm<profile["height"]*.35:
                        result[s][key]=float(arm)
                continue
            elif profile.get("controls") or len(ids)>2048:
                issue=f"解析器は{side}の既存の IK 制御または多数の頂点に対応しません。担当者は実測で足裏を確認してください。"
            else:
                for name in info["objects"]:
                    ob=scene.objects[name].evaluated_get(graph)
                    mods=[m for m in ob.modifiers if m.show_viewport]
                    if (len(mods)!=1 or mods[0].type!="ARMATURE" or mods[0].use_deform_preserve_volume
                        or mods[0].use_bone_envelopes or not mods[0].use_vertex_groups or mods[0].vertex_group):
                        issue=f"解析器は{side}の {name} に線形の骨格変形以外の処理を検出しました。担当者は実際の頂点の検査を使用してください。"
                        break
                    indices=np.array([i for obj,i in ids if obj==name])
                    weights,total=_weights(ob,indices,rig,feet)
                    leg=weights[:,j]
                    if np.any(total<1e-6) or np.any(leg.sum(axis=1)<.999*total):
                        issue=f"{side}の足裏に他の骨の影響があります。担当者は audit-mesh で実際の変形を確認してください。"
                        break
                    offsets=_points(ob,indices)-feet[s][0]
                    samples.extend(np.round(np.column_stack([offsets,leg[:,1]/total]),9).tolist())
            if issue:
                result[s]={"status":"unsupported","message":issue}
            else:
                result[s]={"status":"weighted","objects":info["objects"],"vertices":len(ids),"samples":samples}
        return result
    finally:
        rig.data.pose_position=old
        scene.frame_set(active[0],subframe=active[1])
        bpy.context.view_layer.update()
