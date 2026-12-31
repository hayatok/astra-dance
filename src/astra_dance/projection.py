"""画角検査はカメラの座標に変換した頂点と画面の四辺との最小距離を画素数で返します。"""

import numpy as np


def axes(track):
    eye = np.asarray(track["eye"])
    along = eye - np.asarray(track["center"])
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    horizontal = np.column_stack([-along[:, 1], along[:, 0], np.zeros(len(eye))])
    horizontal /= np.linalg.norm(horizontal, axis=1, keepdims=True)
    optics = np.asarray(track["optics"]) if "optics" in track else np.tile([0., 0., 1.], (len(eye), 1))
    return eye, np.stack((horizontal, np.cross(along, horizontal), -along), axis=2), optics


def margins(local, optics, ratio, width, height):
    """処理は左、右、上、下の順に画面内の余白を返します。負の値は画面外を表します。"""
    px = local[..., :2] * (ratio / optics[..., 2:3]) / np.maximum(local[..., 2:], 1.e-9)
    x, y = np.moveaxis((px - optics[..., :2]) * height, -1, 0)
    return np.stack((width / 2 + x, width / 2 - x, height / 2 - y, height / 2 + y), axis=-1)


def measure(rig, motion, options, layout, bound, helper, regions):
    import bpy
    from mathutils.bvhtree import BVHTree

    scene = bpy.context.scene
    origin_frame = scene.frame_current, scene.frame_subframe
    basis, origin = layout
    groups = options["regions"]
    selection = regions.Selection(rig, motion["rig"], groups)
    track = options["track"]
    eye, axes_local, optics = axes(track)
    transform = basis @ axes_local
    camera = origin + eye @ basis.T
    ratio = track["lens"] / track["sensor"]
    sources = {}
    for spec in groups.values():
        for name in regions.objects(spec):
            obj = scene.objects.get(name)
            if obj is None or obj.type != "MESH" or not bound(obj, rig) or obj.hide_render:
                raise ValueError(f"担当者は撮影する物体 {name} の名前、表示設定と骨格との関連付けを確認してください。")
            sources[name] = obj
    rows = {k: {} for k in groups}
    limits = motion["rig"]["height"] * np.array([0.01, 90.])
    limits[0] = max(.001, limits[0])
    try:
        for frame, labels in options["schedule"].items():
            i = int(frame) - 1
            scene.frame_set(i + 1)
            graph = bpy.context.evaluated_depsgraph_get()
            geo = {}
            for label in labels:
                samples = []
                flags = set()
                for name in regions.objects(groups[label]):
                    if name not in geo:
                        mesh = helper._Mesh(sources[name], graph, BVHTree, allow_empty=True)
                        selected, missing = selection.masks(mesh)
                        indices = mesh.triangles()
                        mask = np.zeros(len(mesh.xyz), bool)
                        mask[indices.ravel()] = True
                        geo[name] = mesh, selected, missing, mask
                    mesh, selected, missing, mask = geo[name]
                    if label in missing:
                        flags.update(missing[label])
                    points = mesh.xyz[mask & selected[label] if label in selected else mask]
                    if len(points):
                        samples.append(points)
                if not samples:
                    rows[label][frame] = dict(vertices=0, missing=sorted(flags))
                    continue
                xyz = (np.vstack(samples) - camera[i]) @ transform[i]
                depth = xyz[:, 2]
                visible = (depth >= limits[0]) & (depth <= limits[1])
                gaps = margins(xyz[visible], optics[i], ratio, options["width"], options["height"])
                rows[label][frame] = dict(
                    vertices=len(xyz), missing=sorted(flags), depth_clipped=int((~visible).sum()),
                    gaps=gaps.min(axis=0).tolist() if len(gaps) else None,
                )
    finally:
        scene.frame_set(origin_frame[0], subframe=origin_frame[1])
    return rows
