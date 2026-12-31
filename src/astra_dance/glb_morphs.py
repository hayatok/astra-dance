"""書き出し処理は変形後の表情の重みと GLB に保存した全時刻の重みを照合します。"""

from __future__ import annotations

from pathlib import Path
import json
import struct

import numpy as np


# 処理は再生差の注意喚起と、書き出し前後の重みが一致するかの判定を分けます。
_PLAYBACK_WARNING = 0.001


def _warnings(curves, peak=None, interpolated_error=None):
    """処理は GLB 全体で負値を含む形状を数え、再生差は実際に調べた時刻だけで報告します。"""
    count = 0
    lowest = 0.
    warnings = []
    for obj, track in curves.items():
        minima = track["values"].min(axis=0)
        count += int(np.count_nonzero(minima < 0))
        index = int(minima.argmin())
        if minima[index] < lowest:
            lowest = float(minima[index])
            target = f"{obj} / {track['names'][index]}"
    if count:
        warnings.append(
            f"GLB の {count} 件の形状に負の重みがあり、{target} の最小値は {lowest:.6g} です。"
            "読込先が負の値を制限する場合があります。担当者は再生時の重みを確認してください。"
        )
    if peak is not None and max(peak["error"], interpolated_error) > _PLAYBACK_WARNING:
        warnings.append(
            f"再生値と保存値の最大差は {peak['error']:.6g} です"
            f"（{peak['object']} / {peak['shape']}、第 {peak['frame']} フレーム）。"
            f"再生値と補間予測の最大差は {interpolated_error:.6g} です。"
            "担当者は読込先の変形範囲と再生時刻を確認してください。"
        )
    return {"negative_targets": count, "warnings": warnings}


def _read(path):
    """処理は Blender が出力した単一バッファの GLB から数値と対応表を読みます。"""
    data = Path(path).read_bytes()
    magic, version, size, n, tag = struct.unpack_from("<4sIII4s", data)
    if magic != b"glTF" or version != 2 or size != len(data) or tag != b"JSON":
        raise ValueError("処理は GLB の形式を確認できません。担当者は Blender の書き出しログを確認してください。")
    meta = json.loads(data[20:20+n].decode("utf8"))
    count, kind = struct.unpack_from("<I4s", data, 20+n)
    if kind != b"BIN\0" or count + 28 + n != len(data):
        raise ValueError("担当者は単一のバイナリ領域を持つ GLB を指定してください。")
    return meta, memoryview(data)[28+n:]


def _array(meta, data, index):
    item = meta["accessors"][index]
    if (item["type"] != "SCALAR" or item["componentType"] != 5126 or "sparse" in item
            or "bufferView" not in item):
        raise ValueError("処理は GLB の重みを検算できません。担当者は単精度の標準的なアニメーション出力を確認してください。")
    view = meta["bufferViews"][item["bufferView"]]
    offset = item.get("byteOffset", 0)
    step = view.get("byteStride", 4)
    if (view["buffer"] != 0 or step < 4 or offset < 0 or item["count"] < 1
            or offset + step * (item["count"] - 1) + 4 > view["byteLength"]):
        raise ValueError("GLB の重みの位置が範囲外です。担当者は再度書き出してください。")
    return np.ndarray((item["count"],), "<f", data, view.get("byteOffset", 0) + offset, strides=(step,))


def read_weights(path):
    """処理はノードと変形の名称、時刻、時刻ごとの全変形の重みを読みます。"""
    meta, data = _read(path)
    curves = {}
    for index, animation in enumerate(meta.get("animations", [])):
        for channel in animation.get("channels", []):
            target = channel["target"]
            if target["path"] != "weights":
                continue
            node = meta["nodes"][target["node"]]
            mesh = meta["meshes"][node["mesh"]]
            names = mesh.get("extras", {}).get("targetNames", [])
            sampler = animation["samplers"][channel["sampler"]]
            seconds = _array(meta, data, sampler["input"])
            values = _array(meta, data, sampler["output"])
            if (not names or len(set(names)) != len(names) or sampler.get("interpolation", "LINEAR") != "LINEAR"
                    or values.size != seconds.size * len(names)
                    or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0)
                    or not np.isfinite(values).all()):
                raise ValueError("処理は表情の時刻と名前を一意に照合できません。担当者は標準の線形補間で出力してください。")
            key = node.get("name")
            if not key or key in curves:
                raise ValueError("処理は表情の出力先を特定できません。担当者は物体名とアニメーションの重複を確認してください。")
            curves[key] = dict(node=target["node"], animation=index, names=names,
                               seconds=seconds, values=values.reshape(len(seconds), -1))
    return curves


def _binding(keys, key, paths):
    row = dict(name=key.name, sources=[])
    driver = keys.animation_data.drivers.find(key.path_from_id("value")) if keys.animation_data else None
    if driver:
        row["driver"] = driver.driver.type
        for variable in driver.driver.variables:
            if variable.type != "SINGLE_PROP":
                continue
            for target in variable.targets:
                if target.id_type != "OBJECT":
                    continue
                ref = (target.id.name if target.id else None, target.data_path)
                if ref in paths:
                    row["sources"].append(paths[ref])
        row["sources"] = sorted(set(row["sources"]))
        if driver.mute or not driver.is_valid:
            row["reason"] = "disabled_driver" if driver.mute else "invalid_driver"
    if not keys.use_relative:
        row["reason"] = "absolute_shapes"
    if key.mute:
        row["reason"] = "muted_shape"
    return row


def capture(meshes, motion, enabled):
    import bpy

    scene = bpy.context.scene
    links = motion["rig"].get("options", {}).get("channels", {})
    paths = {(v["object"], '["' + bpy.utils.escape_identifier(v["property"]) + '"]'): name
             for name, v in links.items()}
    sources = {k: dict(object=v["object"], property=v["property"], targets=[])
               for k, v in links.items()}
    for name in motion["plan"].get("expression", {}).get("curves", {}):
        if name not in sources:
            sources[name] = dict(reason="unmapped_curve", targets=[])
    targets = {}
    scene.frame_set(1)
    for obj in meshes:
        keys = obj.data.shape_keys
        if not keys or len(keys.key_blocks) < 2:
            continue
        fields = [_binding(keys, k, paths) for k in list(keys.key_blocks)[1:]]
        targets[obj.name] = fields
    frames = motion["frames"]
    expected = {}
    if enabled and targets:
        expected = {k: np.empty((frames, len(v)), dtype=np.float32) for k, v in targets.items()}
        objects = {name: scene.objects[name] for name in expected}
        try:
            for frame in range(1, frames+1):
                scene.frame_set(frame)
                graph = bpy.context.evaluated_depsgraph_get()
                for name, obj in objects.items():
                    keys = obj.evaluated_get(graph).data.shape_keys
                    if keys is None or len(keys.key_blocks) != expected[name].shape[1] + 1:
                        raise ValueError(f"処理は {name} の形状を追跡できません。担当者は変形の数と順序を確認してください。")
                    expected[name][frame-1] = [k.value for k in list(keys.key_blocks)[1:]]
        finally:
            scene.frame_set(1)
    return dict(sources=sources, targets=targets, expected=expected, frames=frames, fps=motion["fps"])


def verify(path, captured, enabled):
    """処理は省略された制御元と、書き出した重みの照合結果を別々に返します。"""
    curves = read_weights(path) if enabled else {}
    sources = captured["sources"]
    frames = captured["frames"]
    rate = captured["fps"]
    timeline = np.arange(frames, dtype=float) / rate
    output = []
    errors = []
    for obj, fields in captured["targets"].items():
        track = curves.get(obj)
        for j, field in enumerate(fields):
            item = dict(object=obj, **field)
            output.append(item)
            if not enabled:
                item["reason"] = "not_requested"
            elif "reason" not in item:
                if track is None:
                    item["reason"] = "no_weight_animation"
                elif field["name"] not in track["names"]:
                    item["reason"] = "shape_missing"
                elif len(track["seconds"]) != frames or not np.allclose(
                        track["seconds"], timeline, atol=1.e-6, rtol=2.e-7):
                    item["reason"] = "frame_mismatch"
                else:
                    index = track["names"].index(field["name"])
                    actual = track["values"][:, index]
                    intended = captured["expected"][obj][:, j]
                    delta = np.abs(actual.astype(float) - intended)
                    peak = float(delta.max())
                    item.update(node=track["node"], animation=track["animation"], index=index,
                                frames=frames, max_abs_error=peak, peak_frame=int(delta.argmax()) + 1,
                                value_range=[float(actual.min()), float(actual.max())])
                    errors.append(peak)
                    if peak > .00011:
                        item["reason"] = "value_mismatch"
            if "reason" not in item:
                for source in field["sources"]:
                    sources[source]["targets"].append(dict(node=item["node"], index=item["index"]))
    for row in sources.values():
        if not row["targets"]:
            row.setdefault("reason", "no_verified_direct_target" if enabled else "not_requested")
    skipped = [item for item in output if "reason" in item]
    missing = [key for key, row in sources.items() if "reason" in row]
    status = "disabled" if not enabled else "verified" if output and not skipped and not missing else "partial"
    if enabled and not errors:
        status = "unverified"
    return dict(status=status, requested=enabled, method="glb_weight_readback", frames=frames, fps=rate,
                **_warnings(curves),
                matched=len(output) - len(skipped), omitted_or_unverified=len(skipped), missing_sources=missing,
                sources=sources, targets=output, max_abs_error=max(errors, default=None), tolerance=.00011,
                note="処理は各物体の変形の重みを全フレームで照合します。制御元との対応は直接の参照だけを示します。担当者は材質や骨による表情と実際の再生結果を別に確認してください。")


def _sample_linear(seconds, values, fps, frames):
    """検査処理は時刻を単精度のフレーム番号に変換し、整数位置の再生値を予測します。"""
    keys = np.asarray(seconds, np.float32) * np.float32(fps)
    if len(keys) == 1:
        return np.repeat(values, len(frames), axis=0)
    index = np.searchsorted(keys, frames, side="right").clip(1, len(keys)-1)
    span = keys[index] - keys[index-1]
    ratio = np.clip((frames-keys[index-1]) / span, 0., 1.)[:, None]
    return (1.-ratio) * values[index-1] + ratio * values[index]


def playback(job):
    """検査処理は空のシーンで GLB の形状と再生値を調べます。"""
    import bpy

    curves = read_weights(job["model"])
    fps, count = job["fps"], job["count"]
    requested = np.asarray(job["frames"], int)
    frames = requested - 1
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.
    bpy.ops.import_scene.gltf(filepath=str(job["model"]))
    meshes = [o for o in scene.objects if o.type == "MESH"]
    rigs = [o for o in scene.objects if o.type == "ARMATURE"]
    ranges = {o.name: list(o.animation_data.action.frame_range) for o in rigs
              if o.animation_data and o.animation_data.action}
    candidates = [o for o in meshes if o.data.shape_keys]
    tested, missing = {}, {}
    for label, track in curves.items():
        matches = [o for o in candidates if o.name == label]
        if not matches:
            matches = [o for o in candidates if o.data.name == label or (o.parent and o.parent.name == label)]
        if len(matches) != 1 or any(k not in matches[0].data.shape_keys.key_blocks for k in track["names"]):
            missing[label] = "unresolved_shape"
        elif len(track["seconds"]) != count or not np.allclose(
                track["seconds"], np.arange(count)/fps, atol=1.e-6, rtol=2.e-7):
            missing[label] = "frame_mismatch"
        else:
            tested[label] = matches[0], np.empty((len(frames), len(track["names"])), dtype=np.float32)
    if tested:
        for i, frame in enumerate(frames):
            scene.frame_set(int(frame))
            graph = bpy.context.evaluated_depsgraph_get()
            for label, (obj, data) in tested.items():
                blocks = obj.evaluated_get(graph).data.shape_keys.key_blocks
                data[i] = [blocks[k].value for k in curves[label]["names"]]
    measured, peak, interp_peak, max_offset = {}, None, None, None
    comparisons = 0
    for label, (obj, data) in tested.items():
        track = curves[label]
        keys = track["seconds"]
        expected = track["values"][frames]
        at_integer = _sample_linear(keys, track["values"], fps, frames)
        if not np.isfinite(data).all():
            raise ValueError(f"物体 {label} の表情に無効な値があります。担当者は再生値を確認してください。")
        comparisons += data.size
        delta = np.abs(expected.astype(float) - data)
        i, j = np.unravel_index(delta.argmax(), delta.shape)
        if peak is None or delta[i,j] > peak["error"]:
            peak = dict(error=float(delta[i,j]), frame=int(requested[i]), blender_frame=int(frames[i]),
                        object=label, shape=track["names"][j], stored=float(expected[i,j]), played=float(data[i,j]),
                        estimated=float(at_integer[i,j]), stored_seconds=float(keys[frames[i]]))
        interp_peak = max(interp_peak or 0., float(np.abs(at_integer-data).max()))
        max_offset = max(max_offset or 0., float(np.abs(keys[frames].astype(float)*fps-frames).max()))
        for j in range(len(track["names"])):
            measured[track["node"], j] = data[:,j]
    status = "untested" if not tested else "partial" if missing or len(frames) < count else "tested"
    overlap = None
    if job["groups"]:
        threshold = job["active_above"]
        complete = all(tuple(k) in measured for group in job["groups"].values() for k in group)
        overlap = dict(groups=list(job["groups"]), above=threshold, samples=None, first_frame=None)
        if complete:
            mask = np.ones(len(frames), dtype=bool)
            for group in job["groups"].values():
                mask &= np.maximum.reduce([measured[tuple(k)] for k in group]) > threshold
            overlap["samples"] = int(mask.sum())
            if mask.any():
                overlap["first_frame"] = int(requested[np.argmax(mask)])
        else:
            status = "partial" if tested else "untested"
    return dict(schema="astra.glb-playback/1", blender=bpy.app.version_string, status=status,
                **_warnings(curves, peak, interp_peak),
                fps=fps, frames=count, samples=len(frames) if tested else 0, comparisons=comparisons,
                tested_frames=job["frames"] if len(frames) < count else "all" if tested else [],
                bones=sum(len(r.data.bones) for r in rigs), meshes=len(meshes), vertices=sum(len(o.data.vertices) for o in meshes),
                animation_ranges=ranges, unmatched=missing, weights=len(measured), simultaneous=overlap, peak=peak,
                max_abs_error=peak["error"] if peak else None, max_interpolated_error=interp_peak,
                max_stored_offset_frames=max_offset,
                note="処理は先頭を 1 と数え、Blender では 0 から再生します。処理は保存値との差と、単精度の時刻から線形補間した予測との差を分けます。担当者は表情の見た目、衣装、材質、関節を納品先でも確認してください。")
