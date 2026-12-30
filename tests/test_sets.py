"""試験は既存のシーンに二つの舞台を追加し、向きと既存データの保持を検証します。"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def test_set_inputs():
    import pytest

    from astra_dance import sets

    day = sets.settings()
    assert day["world_strength"] > sets.settings("runway")["world_strength"]
    day["world_strength"] = -1
    assert sets.settings()["world_strength"] > 0
    profile = {"height": 1.70, "origin": [0, 0, 0], "front": [0, -1, 0]}
    with pytest.raises(ValueError, match="daylight"):
        sets.stage(profile, style="bad")
    for fields in (
        {"height": 0},
        {"front": [0, 0, 1]},
        {"front": "110"},
        {"origin": [0, 1]},
        {"front": [1, np.inf, 0]},
        {"origin": [np.nan, 0, 1]},
    ):
        with pytest.raises(ValueError):
            sets.stage({**profile, **fields})


def _read_worker():
    path = Path(__file__).resolve().parents[1] / "src" / "astra_dance" / "worker.py"
    spec = importlib.util.spec_from_file_location("test_studio_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


def _capture(root, profile):
    """検査処理は部材の頂点と照明の位置や向きを身長と正面方向で正規化します。"""
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    height = profile["height"]
    points = []
    powers = []
    for section in root.users_collection[0].children:
        assert section.objects
        for obj in section.objects:
            assert obj.parent == root
            matrix = obj.matrix_world
            if obj.type == "LIGHT":
                powers.append(obj.data.energy / height**2)
                points.extend((matrix.translation, matrix @ Vector((0, 0, -height))))
            else:
                assert obj.type == "MESH" and len(obj.data.materials) == 1
                points.extend(matrix @ v.co for v in obj.data.vertices)
    basis = np.array(
        [np.cross([0.0, 0.0, 1.0], profile["front"]), -np.asarray(profile["front"]), [0.0, 0.0, 1.0]]
    )
    return (np.asarray(points) - profile["origin"]) @ basis.T / height, np.asarray(powers)


def _check_rotations(sets, scene, style):
    from mathutils import Matrix

    base = {"height": 1.7, "front": [0.0, -1.0, 0.0], "origin": [0.0, 0.0, 0.0]}
    tilted = {"height": 2.31, "front": [0.6, -0.8, 0.0], "origin": [0.52, -1.28, 0.34]}
    before = set(scene.objects)
    root = sets.stage(base, style=style)
    assert root["astra_style"] == style and root.parent is None
    assert set(scene.objects) - before == {root, *root.children} == set(root.users_collection[0].all_objects)
    pts, power = _capture(root, base)
    assert len(power) == (6 if style == "daylight" else 12)
    assert np.all(power > 0)
    second = sets.stage(tilted, view="back", style=style)
    assert not set(root.children) & set(second.children)
    for view, angle in [
        (None, math.pi),
        ("side", math.pi / 2),
        ("side", math.pi / 2),
        ("front", 0),
        ("back", math.pi),
        ("three", math.radians(24)),
        ("mv", 0),
    ]:
        if view:
            sets.orient(second, tilted, view)
        actual, energy = _capture(second, tilted)
        expected = pts @ np.asarray(Matrix.Rotation(angle, 3, "Z")).T
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0.0)
        np.testing.assert_allclose(energy, power, rtol=1e-6)
    assert root.matrix_world == Matrix.Identity(4)
    return root


def _run():
    import bpy

    sets = _read_worker().sibling("sets")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    original = bpy.data.worlds.new("Original")
    original.color = (0.05, 0.01, 0.3)
    scene.world = original
    lights = bpy.data.lights.new("Astra Runway | Softbox", "POINT")
    lights.energy = 33.0
    lamp = bpy.data.objects.new(lights.name, lights)
    camera = bpy.data.objects.new("Astra Daylight | Set", bpy.data.cameras.new("Camera"))
    material = bpy.data.materials.new("Astra Daylight | Porcelain")
    material.roughness = 0.76
    mesh = bpy.data.meshes.new("Test")
    mesh.materials.append(material)
    subject = bpy.data.objects.new("Test", mesh)
    for ob in (lamp, camera, subject):
        scene.collection.objects.link(ob)
    scene.camera = camera
    scene.view_settings.exposure = 1.0
    scene.eevee.shadow_ray_count = 1
    day = _check_rotations(sets, scene, "daylight")
    night = _check_rotations(sets, scene, "runway")
    assert (
        scene.world == original and scene.view_settings.exposure == 1.0 and scene.eevee.shadow_ray_count == 1
    )
    for root in (day, night, day):
        env = sets.configure(root)
        bg = next(n for n in env.node_tree.nodes if n.type == "BACKGROUND")
        target = sets.settings(root["astra_style"])
        assert env == scene.world == root["astra_world"]
        np.testing.assert_allclose(bg.inputs["Color"].default_value, target["world_color"])
        np.testing.assert_allclose(bg.inputs["Strength"].default_value, target["world_strength"])
        assert scene.view_settings.view_transform == target["view_transform"]
        assert scene.eevee.shadow_ray_count == target["shadow_ray_count"]
    assert len(bpy.data.worlds) == 3 and day["astra_previous_world"] == original
    assert scene.camera == camera and lamp.data == lights and subject.data.materials[0] == material
    names = day.name, night.name
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "test.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
        scene = bpy.context.scene
        day, night = (scene.objects[name] for name in names)
        assert scene.world == day["astra_world"] and night["astra_world"] != scene.world
        assert scene.camera.name == "Astra Daylight | Set"
        assert scene.objects["Astra Runway | Softbox"].data.energy == 33.0
        assert abs(scene.objects["Test"].data.materials[0].roughness - 0.76) < 1e-6
        np.testing.assert_allclose(day["astra_previous_world"].color, (0.05, 0.01, 0.3))
        assert sets.configure(night) == night["astra_world"]
        assert len(bpy.data.worlds) == 3
    print("Astra sets OK", bpy.app.version_string)


def _reference_scene():
    """試験は床に置いた黒球と灰色球、床から少し浮かせた白球を同じ位置から撮ります。"""
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True
    for x, z, value in [(-0.37, 0.15, 0.015), (0.0, 0.15, 0.18), (0.37, 0.24, 0.8)]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.15, location=(x, 0, z))
        obj = bpy.context.object
        for poly in obj.data.polygons:
            poly.use_smooth = True
        mat = bpy.data.materials.new("Neutral")
        mat.use_nodes = True
        node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        node.inputs["Base Color"].default_value = (value, value, value, 1.0)
        node.inputs["Roughness"].default_value = 0.42
        obj.data.materials.append(mat)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Lens"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = (0.0, -2.22, 0.66)
    camera.rotation_euler = (Vector((0, 0, 0.5)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = 56.0
    camera.data.sensor_fit = "VERTICAL"
    camera.data.sensor_height = 32.0
    return scene


def _render_comparison(folder):
    """担当者が出力先を明示した場合だけ、処理は舞台単独の画像と切替時の画像を作成します。"""
    import bpy

    folder.mkdir()
    sets = _read_worker().sibling("sets")
    profile = {"height": 1.0, "front": [0.0, -1.0, 0.0], "origin": [0.0, 0.0, 0.0]}
    for sequence in [("daylight",), ("runway",), ("daylight", "runway", "daylight")]:
        scene = _reference_scene()
        roots = {style: sets.stage(profile, style=style) for style in dict.fromkeys(sequence)}
        world = sets.configure(roots[sequence[0]])
        if len(sequence) > 1:
            scene.frame_end = len(sequence)
            bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
            for frame, style in enumerate(sequence, 1):
                for name, root in roots.items():
                    for obj in root.children:
                        obj.hide_render = obj.hide_viewport = name != style
                        for flag in ("hide_render", "hide_viewport"):
                            obj.keyframe_insert(data_path=flag, frame=frame)
                spec = sets.settings(style)
                for socket, value in [("Color", spec["world_color"]), ("Strength", spec["world_strength"])]:
                    bg.inputs[socket].default_value = value
                    bg.inputs[socket].keyframe_insert(data_path="default_value", frame=frame)
            path = str(folder / "reference.blend")
            scene.frame_set(1)
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
            scene = bpy.context.scene
        for frame, style in enumerate(sequence, 1):
            scene.frame_set(frame)
            tag = "single" if len(sequence) == 1 else f"switch-{frame}"
            scene.render.filepath = str(folder / f"{tag}-{style}.png")
            bpy.ops.render.render(write_still=True)


def _distances(triangles, targets):
    """処理は透視投影した三角形と各点の最短距離を、その点の奥行きで計算します。"""
    if np.any(triangles[:, :, 2] >= 0) or np.any(targets[:, 2] >= 0):
        raise ValueError("投影の対象にカメラの後方の点があります。担当者はカメラの位置を確認してください。")
    xy = triangles[:, :, :2] / -triangles[:, :, 2:]
    edges = np.roll(xy, -1, axis=1) - xy
    norm = np.maximum((edges**2).sum(axis=-1), 1e-24)
    results = []
    for start in range(0, len(targets), 128):
        batch = targets[start : start + 128]
        distance = -batch[:, 2]
        rel = batch[:, None, None, :2] / distance[:, None, None, None] - xy
        ratio = np.clip((rel * edges).sum(axis=-1) / norm, 0.0, 1.0)
        squared = ((rel - ratio[..., None] * edges) ** 2).sum(axis=-1).min(axis=-1)
        side = rel[..., 0] * edges[..., 1] - rel[..., 1] * edges[..., 0]
        inside = (side > 0).all(axis=-1) | (side < 0).all(axis=-1)
        squared[inside] = 0
        results.append(np.sqrt(squared.min(axis=1)) * distance)
    return np.concatenate(results)


def test_projection():
    import pytest

    triangle = np.array([[[-1.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, -2.0]]])
    # 処理は三角形の内側、辺の上、辺の下、奥行きの違う点を区別します。
    points = np.array([[0.0, 0.1, -1.0], [0.0, 0.0, -1.0], [0.0, -0.3, -1.0], [2.0, 0.0, -3.0]])
    np.testing.assert_allclose(_distances(triangle, points), [0.0, 0.0, 0.3, 0.5])
    with pytest.raises(ValueError, match="カメラ"):
        _distances(triangle, -points)


def _angles(motion):
    """試験は元のモデルを開かずに動作の各点と舞台の位置を比較します。"""
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree

    worker = _read_worker()
    sets = worker.sibling("sets")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 640, 360
    profile = motion["rig"]
    basis, origin = worker.layout(profile)
    height = profile["height"]
    roles = ("face", "head", "l_hand", "r_hand", "l_foot", "r_foot")
    targets = np.stack([motion["positions"][role] for role in roles], axis=1) @ basis.T + origin
    cameras = {k: worker.studio_camera(profile, k, motion) for k in ("front", "side", "back", "three")}
    summary = {}
    for style in ("daylight", "runway"):
        root = sets.stage(profile, style=style)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        points, triangles, accents = [], [], []
        for item in root.children:
            if item.type != "MESH":
                continue
            if item.users_collection[0]["astra_role"] in ("coral", "white"):
                v = item.data.vertices
                accents.extend(
                    [[item.matrix_world @ v[i].co for i in tri.vertices] for tri in item.data.loop_triangles]
                )
            obj = item.evaluated_get(graph)
            offset = len(points)
            points.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
            triangles.extend([offset + i for i in tri.vertices] for tri in obj.data.loop_triangles)
        tree = BVHTree.FromPolygons(points, triangles, all_triangles=True)

        def blocked(eye, coordinates, tree=tree):
            n = 0
            for pt in coordinates.reshape(-1, 3):
                ray = Vector(pt) - eye
                n += int(tree.ray_cast(eye, ray.normalized(), ray.length)[2] is not None)
            return n

        control = Vector(origin + basis @ [0.0, 6.0 * height, 0.64 * height])
        result = {"through_wall": blocked(control, targets), "blocked": {}, "near": {}}
        for view, cam in cameras.items():
            # 試験は舞台の逆回転をカメラと対象点に掛け、同じ三角形の集合を再利用します。
            inverse = sets.orient(root, profile, view).matrix_world.inverted()
            transform = np.asarray(inverse)
            rotated = targets @ transform[:3, :3].T + transform[:3, 3]
            result["blocked"][view] = blocked(inverse @ cam.matrix_world.translation, rotated)
        camera = cameras["three"].matrix_world.inverted()
        transform = np.asarray(camera)
        projected = targets @ transform[:3, :3].T + transform[:3, 3]
        pivot = Vector(origin)
        for angle in (0, 8, 16, 24, 32):
            rot = (
                Matrix.Translation(pivot)
                @ Matrix.Rotation(math.radians(angle), 4, "Z")
                @ Matrix.Translation(-pivot)
            )
            transform = np.asarray(camera @ rot)
            bands = np.array(accents) @ transform[:3, :3].T + transform[:3, 3]
            face, left, right = (_distances(bands, projected[:, i]) / height for i in (0, 2, 3))
            result["near"][angle] = [int((face < 0.10).sum()), int((np.minimum(left, right) < 0.04).sum())]
        summary[style] = result
    return summary


def test_blender_studios(tmp_path):
    import pytest

    from astra_dance.bridge import blender_path

    try:
        blender = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    command = [
        blender,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "13",
        "--python",
        str(Path(__file__).resolve()),
    ]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, timeout=120, check=False)
    output = (result.stdout + result.stderr).decode("utf-8", "replace")
    assert result.returncode == 0 and "Astra sets OK" in output, output


if __name__ == "__main__":
    import bpy

    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("担当者は初期状態の Blender をバックグラウンドで起動して試験を実行してください。")
    sys.dont_write_bytecode = True
    _run()
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1 :]
        if len(args) == 2 and args[0] == "--pictures":
            _render_comparison(Path(args[1]).resolve())
        elif len(args) > 1 and args[0] == "--angles":
            for filename in args[1:]:
                print(json.dumps(_angles(json.loads(Path(filename).read_text(encoding="utf-8")))))
