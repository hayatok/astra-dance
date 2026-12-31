"""書き出し処理は変形後の表情の重みと GLB に保存した全時刻の重みを照合します。"""

from __future__ import annotations

from pathlib import Path
import json
import struct

import numpy as np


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
            for target in variable.targets:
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
                matched=len(output) - len(skipped), omitted_or_unverified=len(skipped), missing_sources=missing,
                sources=sources, targets=output, max_abs_error=max(errors, default=None), tolerance=.00011,
                note="処理は各物体の変形の重みを全フレームで照合します。制御元との対応は直接の参照だけを示します。担当者は材質や骨による表情と実際の再生結果を別に確認してください。")
