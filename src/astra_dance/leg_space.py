"""検査処理は骨と足裏から左右の脚の間隔を推定し、実際の形状を確認する区間を返します。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    # Blender は同じファイルから基準姿勢を計測します。計測処理は外部の Python 環境を参照しません。
    from .kinematics import dot, mv, norm, reconstruct, unit
    from .motion import validate_motion
    from .reference import runs
    from .rig import Skeleton
    from .rock import levers
    from .sole_fit import _samples, _surface


@dataclass(frozen=True)
class _Foot:
    source: str
    ends: np.ndarray
    weights: np.ndarray
    width: float
    shoe: float
    ankle: float
    calf: float
    knee: float


def _sole(sk, side):
    """処理は靴底を前後に分け、各部分の幅の中点とすねの影響を調べます。"""
    surface = _surface(sk, side, _samples(sk, side))
    if surface is None:
        return None
    shoe, shin = surface
    xyz = (shoe + shin) / sk.leg
    front = -xyz[:, 1]
    lo, hi = front.min(), front.max()
    if not 0.10 <= hi - lo <= 0.70:
        return None
    groups = (front < (lo + hi) / 2, front >= (lo + hi) / 2)
    if any(mask.sum() < 2 for mask in groups):
        return None
    lateral = [xyz[mask, 0] for mask in groups]
    width = max(np.ptp(row) for row in lateral)
    if not 0.045 <= width <= 0.36:
        return None
    center = [(row.min() + row.max()) / 2 for row in lateral]
    # 足裏の各座標は足首とすねの影響の和です。処理は各領域の代表値を使って計算量を抑えます。
    weights = norm(shin) / np.maximum(norm(shoe + shin), 1.0e-12)
    return lo, hi, width, center, [np.median(weights[mask]) for mask in groups]


def _foot(sk, side, *, calibrated=True):
    """検査処理は脚長を単位として靴の向きと部位ごとの半径を推定します。"""
    ankle = sk.point(side + "_foot")
    samples = _sole(sk, side) if calibrated else None
    if samples is not None:
        lo, hi, width, center, weights = samples
        source = "sole"
    else:
        toe, heel = levers(sk, side)
        lo, hi = -heel / sk.leg, toe / sk.leg
        width = np.clip((hi - lo) * 0.45, 0.10, 0.18)
        x = sk.point(side + "_toe")[0] - ankle[0] if side + "_toe" in sk.roles else 0.0
        center = [0.0, np.clip(x / sk.leg, -width, width)]
        weights = [0.0, 0.0]
        row = sk.rig.get("sole_profile", {}).get(side, {})
        source = "lever" if "toe_lever" in row or "heel_lever" in row else "bone"
    sole = min(0.49 * width, (hi - lo) * 0.45)
    base = -ankle[2] / sk.leg + min(sole * 0.67, 0.05)
    ends = np.column_stack((center, [-lo - sole, -hi + sole], [base, base]))
    calf = np.clip(0.54 * width, 0.060, 0.110)
    lower = np.clip(0.31 * width, 0.041, 0.066)
    knee = np.clip(0.49 * width, 0.060, 0.095)
    return _Foot(source, ends, np.array(weights), width, sole, lower, calf, knee)


def _segments(p, q, a, b):
    """処理は二つの線分の最短距離を求めます。長さがゼロの線分は点として扱います。"""
    u, v, w = q - p, b - a, p - a
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    uw, vw = dot(u, w), dot(v, w)

    def clamp(value, length):
        return np.clip(value / np.maximum(length, 1.0e-30), 0.0, 1.0)[..., None]

    # 線分の内側に共通垂線の足がない場合、少なくとも一方の最近点が端点になります。
    det = np.maximum(uu * vv - uv * uv, 0.0)
    s, t = uv * vw - vv * uw, uu * vw - uv * uw
    interior = (det > 1e-13 * uu * vv) & (0 <= s) & (s <= det) & (0 <= t) & (t <= det)
    best = np.minimum(norm(w - clamp(vw, vv) * v), norm(w + u - clamp(vw + uv, vv) * v))
    best = np.minimum(best, norm(w + clamp(-uw, uu) * u))
    best = np.minimum(best, norm(w - v + clamp(uv - uw, uu) * u))
    d = np.maximum(det, 1e-30)
    inside = norm(w + (s / d)[..., None] * u - (t / d)[..., None] * v)
    return np.where(interior, inside, best)


def _links(body, side, shape):
    sk = body.sk
    foot, shin = [sk.roles[side + "_" + part] for part in ("foot", "shin")]
    ankle = body.pos[foot] / sk.leg
    knee = body.pos[shin] / sk.leg
    axis = unit(knee - ankle)
    ends = [
        ankle + mv(body.delta[foot], v * (1.0 - w)) + mv(body.delta[shin], v * w)
        for v, w in zip(shape.ends, shape.weights)
    ]
    heel, toe = ends
    neck = ankle + 0.04 * axis
    half = ankle + 0.40 * (knee - ankle)
    upper = knee - 0.15 * axis
    # 処理は靴底に沿った部分、かかとから足首まで、すねの下部と上部、膝を分けます。
    start = np.stack([heel, heel, neck, half, knee], axis=1)
    stop = np.stack([toe, ankle - 0.03 * axis, half, upper, knee], axis=1)
    radii = np.array([shape.shoe, shape.ankle, shape.ankle, shape.calf, shape.knee])
    return start, stop, radii


def _measurements(body, shapes, *, front=False):
    a, b, x = _links(body, "l", shapes["l"])
    c, d, y = _links(body, "r", shapes["r"])
    if front:
        for p in (a, b, c, d):
            p[..., 1] = 0.0
    distances = _segments(a[:, :, None], b[:, :, None], c[:, None], d[:, None])
    gaps = distances - x[None, :, None] - y[None, None, :]
    return _pairs(gaps)


def _pairs(gaps):
    # 検査処理は膝と反対側のすねが近接する場合も、すねの検査に含めます。
    return {
        "shoe_shoe": gaps[:, :2, :2].min(axis=(1, 2)),
        "l_shoe_shin": gaps[:, :2, 2:].min(axis=(1, 2)),
        "r_shoe_shin": gaps[:, 2:, :2].min(axis=(1, 2)),
        "shin_shin": np.minimum(gaps[:, 2:4, 2:].min(axis=(1, 2)), gaps[:, 4, 2:4].min(axis=1)),
        "knee_knee": gaps[:, 4, 4],
    }


def _traces(motion, sk, shapes, *, front=False, samples=None):
    n = motion["frames"]
    traces = {}
    step = 1024 if samples is None else 128
    for first in range(0, n, step):
        sl = slice(first, min(first + step, n))
        rotations = {bone: q[sl] for bone, q in motion["rotations"].items()}
        body = reconstruct(sk, motion["root"][sl], rotations, motion["fps"])
        values_by_part = (
            _measurements(body, shapes, front=front) if samples is None else _hulls(body, samples)
        )
        for key, values in values_by_part.items():
            if key not in traces:
                traces[key] = np.empty(n)
            traces[key][sl] = values
    return traces


_PARTS = {
    "shoe_shoe": ("shoe_shoe", "l_foot,r_foot", "左右の靴"),
    "l_shoe_shin": ("shoe_shin", "l_foot,r_shin", "左の靴と右のすねまたは膝"),
    "r_shoe_shin": ("shoe_shin", "r_foot,l_shin", "右の靴と左のすねまたは膝"),
    "shin_shin": ("shin_shin", "l_shin,r_shin", "すねと反対側のすねまたは膝"),
    "knee_knee": ("knee_knee", "l_shin,r_shin", "左右の膝"),
}
_ADVICE = {
    "shoe_shoe": (
        "担当者は着地点を保ち、動かす足の軌道が反対の靴を前後に回り込むように swing を調整してください。",
        "担当者は上と横からつま先とかかとの隙間を確認し、着地時の足滑りも調べてください。",
    ),
    "shoe_shin": (
        "担当者は靴を通す時刻と高さを確認し、動かす足の軌道を反対のすねから前後に離してください。",
        "担当者は前後のフレームを含め、靴の縁が反対側のすねや膝を横切らないか斜めから確認してください。",
    ),
    "shin_shin": (
        "担当者は、支える側のつま先を一つ前の着地で少し外へ向ける案と、脚を通す奥行きを変える案を比べてください。",
        "担当者は膝から足首までの輪郭を正面と側面で確認し、支える靴の向きが接地中に変わらないか調べてください。",
    ),
    "knee_knee": (
        "担当者は膝が内側へ向かう時刻を確認し、着地する靴と骨盤の向きの組み合わせを見直してください。",
        "担当者は膝の前後差を斜めから確認し、膝を曲げる向きと体を支える脚も比較してください。",
    ),
}


def leg_space(motion, *, limit=8, dimensions=None):
    """処理は左右の脚の推定間隔をミリメートルで記録し、重なる区間を確認候補として返します。

    limit は処理が出力する区間数の上限です。担当者は全区間を読む場合に None を指定してください。
    処理は推定した隙間が小さい順に候補を返し、指定件数を超えた区間も部位別の集計に含めます。
    担当者は必要に応じて leg_dimensions が同じモデルから作成した対応表を dimensions に指定できます。
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError(
            "担当者は limit に 0 以上の整数を指定してください。全区間の確認には None を指定できます。"
        )
    validate_motion(motion)
    sk = Skeleton(motion["rig"])
    scale = sk.rig.get("unit_scale", 1.0)
    if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            "担当者はリグの unit_scale に 1 単位に対応するメートル数を正の有限値で指定してください。"
        )
    mm = sk.leg * scale * 1000.0
    beats = np.asarray(motion["beat"])
    meter = motion["plan"]["score"]["meter"]
    if dimensions is None:
        samples = None
        shapes = {s: _foot(sk, s) for s in "lr"}
        geometry = {
            side: {
                "source": shape.source,
                "width_mm": round(float(shape.width * mm), 3),
                "radius_mm": {
                    part: round(float(getattr(shape, part) * mm), 3)
                    for part in ("shoe", "ankle", "calf", "knee")
                },
            }
            for side, shape in shapes.items()
        }
    else:
        shapes = {}
        samples = _checked_dimensions(sk.rig, dimensions)
        geometry = {
            s: {"source": "surface", "points": sum(len(v) for k, v in samples.items() if k.startswith(s))}
            for s in "lr"
        }
    minima = {}
    candidates = []
    for key, values in _traces(motion, sk, shapes, samples=samples).items():
        if not np.isfinite(values).all():
            raise ValueError("脚の間隔を計算できません。担当者はリグの寸法と腰の座標を確認してください。")
        nearest = int(np.argmin(values))
        minima[key] = {"gap_mm": round(float(values[nearest] * mm), 5), "frame": nearest + 1}
        for a, b in runs(values < 0.0):
            i = int(a) + int(np.argmin(values[a:b]))
            candidates.append((float(values[i] * mm), i, key, int(a), int(b)))
    counts = Counter(_PARTS[key][0] for _, _, key, _, _ in candidates)
    issues = []
    for gap, i, key, a, b in sorted(candidates)[:limit]:
        code, part, name = _PARTS[key]
        suggestion, verify = _ADVICE[code]
        issues.append(
            {
                "code": code,
                "level": "review",
                "part": part,
                "frames": [a + 1, b],
                "peak_frame": i + 1,
                "beats": [round(float(beats[j]), 4) for j in (a, b - 1)],
                "bars": [int(beats[j] // meter) + 1 for j in (a, b - 1)],
                "value": round(gap, 5),
                "threshold": 0.0,
                "unit": "mm",
                "cause": f"検査処理は、{name}の位置と太さから推定した形状の重なりを検出しました。",
                "suggestion": suggestion,
                "affected": ["foot", "shin", "thigh", "pelvis"],
                "verify": verify,
            }
        )
    return {
        "schema": "astra.leg_space/1",
        "frames": motion["frames"],
        "summary": {
            "reviews": len(candidates),
            "counts": dict(counts),
            "omitted": len(candidates) - len(issues),
        },
        "minima": minima,
        "geometry": geometry,
        "issues": issues,
        "note": (
            (
                "検査処理は靴と脚の太さを近似します。"
                if samples is None
                else "検査処理は脚の代表点を複数方向に投影し、最も分離する方向の隙間を推定します。"
            )
            + "負の隙間は近似形状の重なりを示します。"
            "担当者は audit-legs で全フレームを検査し、実際の靴、すね、膝と衣装を複数の方向から確認してください。"
        ),
    }


def _axes(order):
    """処理は整数の格子から、平行な重複を除いた投影方向を取り出します。"""
    coords = np.arange(-order, order + 1)
    i, j, k = np.meshgrid(coords, coords, coords)
    v = np.column_stack((i.ravel(), j.ravel(), k.ravel()))
    half = (
        (v[:, 0] > 0) | ((v[:, 0] == 0) & (v[:, 1] > 0)) | ((v[:, 0] == 0) & (v[:, 1] == 0) & (v[:, 2] > 0))
    )
    directions = v[half & (np.gcd.reduce(abs(v), axis=1) == 1)]
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def _capture(worker, rig, profile, leg):
    """処理は基準姿勢の左右の脚を、頂点への骨の影響と面の位置で分けます。"""
    import bpy

    sole = worker.sibling("sole")
    roles = profile["roles"]
    basis, origin = worker.layout(profile)
    labels = {
        roles[side + "_" + part]: (i, j)
        for i, side in enumerate("lr")
        for j, part in enumerate(("thigh", "shin", "foot"))
    }
    labels.update({roles[s + "_toe"]: (i, 2) for i, s in enumerate("lr") if s + "_toe" in roles})
    deform = {b.name for b in rig.data.bones if b.use_deform}
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    buffers = {}
    for obj in bpy.context.scene.objects:
        if not sole._affects(obj, rig) or obj.name not in graph.view_layer.objects:
            continue
        ev = obj.evaluated_get(graph)
        xyz = ((sole._points(ev) - origin) @ basis) / leg
        tri = np.empty((len(ev.data.loop_triangles), 3), np.int32)
        ev.data.loop_triangles.foreach_get("vertices", tri.ravel())
        if not len(tri) or not len(xyz):
            continue
        indices = {g.index: labels.get(g.name) for g in ev.vertex_groups if g.name in deform}
        if not any(v is not None for v in indices.values()):
            continue
        weight = np.zeros((len(xyz), 2, 3))
        total = np.zeros(len(xyz))
        for v in ev.data.vertices:
            for member in v.groups:
                if member.group not in indices:
                    continue
                total[v.index] += member.weight
                ix = indices[member.group]
                if ix is not None:
                    weight[v.index, ix[0], ix[1]] += member.weight
        weight /= np.maximum(total, 1e-10)[:, None, None]
        for i, s in enumerate("lr"):
            own = weight[:, i].sum(axis=1)
            if own.max() < 0.5:
                continue
            shoe, knee = [
                ((np.array(profile["bones"][roles[s + "_" + k]]["head"]) - origin) @ basis) / leg
                for k in ("foot", "shin")
            ]
            center = xyz[tri].mean(axis=1)
            z = center[:, 2]
            valid = (z < knee[2] + 0.09) & (own[tri].mean(axis=1) > 0.5)
            if not np.any(valid):
                continue
            if not sole._linear(ev):
                raise ValueError(
                    "脚の計測には単純な線形の骨格変形が必要です。担当者は audit-legs で変形後の面を検査してください。"
                )
            # 処理は靴の前後、すねの上下、膝に分け、隣り合う部分で面の縁を共有します。
            tag = np.where(
                z <= shoe[2] + 0.02,
                np.where((shoe[1] - center[:, 1]) > 0.08, 0, 1),
                np.where(z < (knee[2] + shoe[2]) * 0.5, 2, np.where(z < knee[2] - 0.09, 3, 4)),
            )
            for j in range(5):
                chosen = np.unique(tri[valid & (tag == j)].ravel())
                chosen = chosen[own[chosen] > 0.95]
                if len(chosen):
                    data = np.column_stack([xyz[chosen], weight[chosen, i] / own[chosen, None]])
                    buffers.setdefault(s + str(j), []).append(data)
    if len(buffers) != 10 or any(sum(map(len, v)) < 3 for v in buffers.values()):
        raise ValueError(
            "計測処理は左右の靴、すね、膝を十分に分離できません。担当者は audit-legs で面の選択と交差を確認してください。"
        )
    return {k: np.vstack(v) for k, v in buffers.items()}


def _extremes(cloud, order=1):
    normals = _axes(order)
    groups = {}
    for k, values in cloud.items():
        d = values[:, :3] @ normals.T
        keep = np.unique(np.concatenate([d.argmax(axis=0), d.argmin(axis=0)]))
        groups[k] = values[keep]
    return groups


def _ranges(body, side, samples, normals):
    sk = body.sk
    indices = [sk.roles[side + "_" + k] for k in ("thigh", "shin", "foot")]
    lo, hi = [], []
    for j in range(5):
        rows = samples[side + str(j)]
        weights = rows[:, 3:]
        points = rows[:, :3]
        current = np.zeros((body.n, len(rows), 3))
        for i, name in enumerate(indices):
            if np.any(weights[:, i] > 0):
                offset = points - sk.head[name] / sk.leg
                pose = offset @ body.delta[name].transpose(0, 2, 1) + body.pos[name][:, None, :] / sk.leg
                current += pose * weights[:, i, None]
        values = current @ normals.T
        lo.append(values.min(axis=1))
        hi.append(values.max(axis=1))
    return np.stack(lo, axis=1), np.stack(hi, axis=1)


def _hulls(body, samples, order=4):
    """処理は各方向で左右の投影範囲の間隔を測り、分離する方向が一つでもある組を除きます。"""
    normals = _axes(order)
    lmin, lmax = _ranges(body, "l", samples, normals)
    rmin, rmax = _ranges(body, "r", samples, normals)
    gaps = np.maximum(lmin[:, :, None] - rmax[:, None], rmin[:, None] - lmax[:, :, None]).max(axis=-1)
    return _pairs(gaps)


def _identity(rig):
    from .io import fingerprint

    return fingerprint(
        {
            k: rig.get(k)
            for k in (
                "signature",
                "front",
                "floor",
                "origin",
                "roles",
                "controls",
                "scale",
                "unit_scale",
                "meshes",
                "vertices",
                "bounds",
            )
        }
    )


def _checked_dimensions(rig, data):
    from numbers import Real

    error = "脚の計測値を使えません。担当者は同じモデルと対応表から leg_dimensions で計測し直してください。"
    expected = {side + str(j) for side in "lr" for j in range(5)}
    if (
        not isinstance(data, dict)
        or data.get("schema") != "astra.leg_dimensions/1"
        or data.get("rig_id") != _identity(rig)
    ):
        raise ValueError(error)
    groups = data.get("groups")
    if not isinstance(groups, dict) or set(groups) != expected:
        raise ValueError(error)
    result = {}
    for k, rows in groups.items():
        if (
            not isinstance(rows, list)
            or not 3 <= len(rows) <= 26
            or any(
                not isinstance(row, list)
                or len(row) != 6
                or any(not isinstance(v, Real) or isinstance(v, bool) for v in row)
                for row in rows
            )
        ):
            raise ValueError(error)
        try:
            values = np.asarray(rows, dtype=float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(error) from exc
        weights = values[:, 3:]
        if (
            not np.isfinite(values).all()
            or np.max(abs(values[:, :3])) > 16.0
            or len(np.unique(values[:, :3], axis=0)) < 3
            or weights.min() < 0
            or weights.max() > 1
            or np.any(abs(weights.sum(axis=1) - 1) > 1e-5)
        ):
            raise ValueError(error)
        result[k] = values
    return result


def _run(model, data, blender):
    import os
    import subprocess
    import tempfile

    from .bridge import blender_path
    from .io import encode, read

    src = Path(model).resolve(strict=True)
    if src.suffix.lower() not in (".glb", ".gltf", ".blend", ".fbx", ".vrm"):
        raise ValueError(
            "担当者は inspect-rig で読み込んだ .glb、.gltf、.blend、.fbx、.vrm のモデルを指定してください。"
        )
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="astra-legs-") as folder:
        job = Path(folder) / "rig.json"
        target = Path(folder) / "legs.json"
        job.write_text(encode(data), encoding="utf8")
        args = [
            blender_path(blender),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--threads",
            "4" if "motion" in data else "1",
            "--python-exit-code",
            "13",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            str(src),
            str(job),
            str(target),
        ]
        proc = subprocess.run(
            args, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
        )
        info = read(target) if target.exists() else {}
        if "error" in info:
            raise ValueError(info["error"])
        if proc.returncode or not info:
            details = proc.stdout.decode("utf8", errors="replace")[-1200:]
            raise RuntimeError(
                "Blender は脚の計測を完了できませんでした。担当者は記録を確認してください。\n" + details
            )
    return info


def leg_dimensions(model, rig, *, blender=None):
    """計測処理は Blender で基準姿勢を読み取り、脚の代表点と骨の影響を記録します。

    担当者は衣装やモデルを替えたときに再計測し、結果を元モデルと同じ範囲で管理してください。
    """
    sk = Skeleton(rig)
    if rig.get("controls"):
        raise ValueError(
            "計測処理は制御用の骨から変形を再現できません。担当者は audit_legs で実際の形状を確認してください。"
        )
    info = _run(model, {"rig": rig, "leg": sk.leg}, blender)
    data = {"schema": "astra.leg_dimensions/1", "rig_id": _identity(rig), "groups": info}
    _checked_dimensions(rig, data)
    return data


def audit_legs(model, motion, *, frames=None, blender=None):
    """検査処理は Blender でモデルを動かし、左右の脚と靴の表面の交差を確認します。

    担当者が frames を省いたとき、処理は全フレームを調べます。担当者は一部を調べるとき、
    1 から数えたフレーム番号を重複なく昇順に指定してください。
    """
    from itertools import pairwise
    from numbers import Integral

    from .refine import motion_id

    validate_motion(motion)
    n = motion["frames"]
    error = "担当者は frames に動作内の 1 以上の整数を重複なく昇順に指定してください。"
    if frames is None:
        frames = list(range(1, n + 1))
    else:
        if (
            not isinstance(frames, (list, tuple, range, np.ndarray))
            or getattr(frames, "ndim", 1) != 1
            or not 0 < len(frames) <= n
        ):
            raise ValueError(error)
        if any(not isinstance(v, Integral) or isinstance(v, bool) for v in frames):
            raise ValueError(error)
        frames = list(map(int, frames))
        if frames[0] < 1 or frames[-1] > n or any(b <= a for a, b in pairwise(frames)):
            raise ValueError(error)
    sk = Skeleton(motion["rig"])
    result = _run(model, {"motion": motion, "frames": frames, "leg": sk.leg}, blender)
    result.update(
        schema="astra.leg_audit/1",
        plan_id=motion["plan_id"],
        motion_id=motion_id(motion),
        rig_id=_identity(sk.rig),
    )
    return result


_REGIONS = ("shoe", "shin", "knee")


def _face_groups(worker, rig, profile, leg, sole):
    """処理は基準姿勢で面の所属を定めます。面の三角形への分割は変形後に読み直します。"""
    import bpy

    roles, bones = profile["roles"], profile["bones"]
    roots = {}
    for s in "lr":
        chain = {roles[s + "_thigh"]}
        while more := {k for k, v in bones.items() if v["parent"] in chain} - chain:
            chain.update(more)
        roots[s] = (None, None, chain, None)
    scene = bpy.context.scene
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    heights = {s: tuple(bones[roles[s + "_" + k]]["head"][2] for k in ("foot", "shin")) for s in "lr"}
    ceiling = max(v[1] for v in heights.values()) + 0.09 * leg
    parts = {s + "_" + k: {"objects": [], "triangles": 0} for s in "lr" for k in _REGIONS}
    tracked = {}
    for obj in scene.objects:
        if not sole._affects(obj, rig) or obj.name not in graph.view_layer.objects:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.data
        if not mesh.vertices or not mesh.polygons:
            continue
        xyz = sole._points(ev)
        if xyz[:, 2].min() > ceiling:
            continue
        starts = np.empty(len(mesh.polygons), np.int32)
        corners = np.empty(len(mesh.loops), np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        mesh.loops.foreach_get("vertex_index", corners)
        count = np.diff(np.r_[starts, len(corners)])
        height = np.add.reduceat(xyz[corners, 2], starts) / count
        near = height <= ceiling
        ids = np.unique(corners[np.repeat(near, count)])
        if not len(ids):
            continue
        weights, total = sole._weights(ev, ids, rig, roots)
        strength = np.zeros((len(xyz), 2))
        strength[ids] = weights[:, :, 0] / np.maximum(total[:, None], 1e-8)
        labels = np.zeros(len(starts), np.int8)
        regions = {}
        for j, s in enumerate("lr"):
            ankle, knee = heights[s]
            own = np.add.reduceat(strength[corners, j], starts) > 0.5 * count
            low = height <= ankle + 0.02 * leg
            high = height >= knee - 0.09 * leg
            masks = (low, ~low & ~high, ~low & high & (height <= knee + 0.09 * leg))
            for i, (part, region) in enumerate(zip(_REGIONS, masks)):
                selected = own & region
                if not np.any(selected):
                    continue
                key = s + "_" + part
                parts[key]["objects"].append(obj.name)
                parts[key]["triangles"] += int(np.sum(count[selected] - 2))
                labels[selected] = 1 + j * 3 + i
                regions[key] = (1 + j * 3 + i, np.unique(corners[np.repeat(selected, count)]))
        if regions:
            tracked[obj.name] = (sole._topology(ev), labels, regions)
    missing = [k for k, v in parts.items() if not v["triangles"]]
    if missing:
        raise ValueError(
            f"検査処理は {', '.join(missing)} の面を選べませんでした。担当者はリグの対応、ウェイト、表示設定を確認してください。"
        )
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return tracked, parts


def _frame(tracked, parts, sole, graph, scene):
    areas = {k: [] for k in parts}
    for name, (expected, labels, regions) in tracked.items():
        ev = scene.objects[name].evaluated_get(graph)
        if sole._topology(ev) != expected or expected[-1]:
            raise ValueError(
                f"検査処理は {name} の面を追跡できません。担当者は頂点数や面の対応を変える設定を確認してください。"
            )
        xyz = sole._points(ev)
        if not np.isfinite(xyz).all():
            raise ValueError(
                f"検査処理は {name} の無効な座標を検出しました。担当者はモデルの変形を確認してください。"
            )
        cache = {}
        for key, (label, ids) in regions.items():
            pts = xyz[ids]
            areas[key].append((pts.min(axis=0), pts.max(axis=0), ev.data, xyz, labels, label, cache))
    return areas


def _tree(area, low, high):
    from mathutils.bvhtree import BVHTree

    points, faces = [], []
    offset = 0
    for minimum, maximum, mesh, xyz, labels, label, cache in area:
        if np.any(minimum > high) or np.any(maximum < low):
            continue
        if not cache:
            triangles = mesh.loop_triangles
            tri = np.empty((len(triangles), 3), np.int32)
            polygons = np.empty(len(triangles), np.int32)
            triangles.foreach_get("vertices", tri.ravel())
            triangles.foreach_get("polygon_index", polygons)
            cache["tri"], cache["part"] = tri, labels[polygons]
        tri = cache["tri"][cache["part"] == label]
        # 処理は比較する両方の領域が重なる範囲に達しない三角形だけを除きます。
        outside = np.column_stack([xyz < low, xyz > high])
        tri = tri[~np.all(outside[tri], axis=1).any(axis=1)]
        if not len(tri):
            continue
        ids, compact = np.unique(tri.ravel(), return_inverse=True)
        points.append(xyz[ids])
        faces.append(compact.reshape(-1, 3) + offset)
        offset += len(ids)
    if not points:
        return None
    return BVHTree.FromPolygons(np.vstack(points).tolist(), np.vstack(faces).tolist(), all_triangles=True)


def _hits(first, second):
    low = np.maximum(np.min([v[0] for v in first], axis=0), np.min([v[0] for v in second], axis=0))
    high = np.minimum(np.max([v[1] for v in first], axis=0), np.max([v[1] for v in second], axis=0))
    if np.any(low > high):
        return 0
    a, b = _tree(first, low, high), _tree(second, low, high)
    return len(a.overlap(b)) if a is not None and b is not None else 0


def _actual(worker, rig, motion, frames, leg):
    import bpy

    sole = worker.sibling("sole")
    worker.apply_animation(rig, motion)
    tracked, parts = _face_groups(worker, rig, motion["rig"], leg, sole)
    pairs = [
        {"pair": ["l_" + a, "r_" + b], "frames": [], "max_intersecting_triangles": 0}
        for a in _REGIONS
        for b in _REGIONS
    ]
    contacts = set()
    scene = bpy.context.scene
    for f in frames:
        scene.frame_set(f)
        areas = _frame(tracked, parts, sole, bpy.context.evaluated_depsgraph_get(), scene)
        for item in pairs:
            a, b = item["pair"]
            count = _hits(areas[a], areas[b])
            if count:
                item["frames"].append(f)
                item["max_intersecting_triangles"] = max(count, item["max_intersecting_triangles"])
                contacts.add(f)
        del areas
    return {
        "blender": bpy.app.version_string,
        "samples": len(frames),
        "tested_frames": frames,
        "intersections": pairs,
        "parts": parts,
        "summary": {"intersecting_frames": len(contacts), "pairs": sum(bool(v["frames"]) for v in pairs)},
        "note": (
            "検査処理は選択した面の間で、指定フレームに交差する三角形の組を数えます。"
            "担当者は parts で選択した物体と衣装を確認してください。処理は面が交わらない完全な包含やフレーム間を調べません。"
        ),
    }


def _blender(model, source, target):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("worker", Path(__file__).with_name("worker.py"))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    job = json.loads(Path(source).read_text(encoding="utf8"))
    profile = job.get("motion", job)["rig"]
    try:
        worker.open_model(model)
        rig = worker.armature(profile["armature"])
        if "motion" in job:
            info = _actual(worker, rig, job["motion"], job["frames"], job["leg"])
        else:
            worker.check_rest(rig, profile)
            vertices = _capture(worker, rig, profile, job["leg"])
            info = {k: np.round(v, 8).tolist() for k, v in _extremes(vertices).items()}
    except (ValueError, RuntimeError) as exc:
        info = {"error": str(exc)}
    Path(target).write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    import sys

    _blender(*sys.argv[sys.argv.index("--") + 1 :])
