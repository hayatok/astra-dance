"""試験処理は全三角形を使った Blender の基準値と実装の検査結果を比較します。"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def _worker():
    source = Path(__file__).resolve().parents[1] / "src" / "astra_dance" / "worker.py"
    spec = importlib.util.spec_from_file_location("mesh_test_worker", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference(obj, graph):
    from mathutils.bvhtree import BVHTree

    current = obj.evaluated_get(graph)
    mesh = current.data
    mat = np.asarray(current.matrix_world)
    xyz = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32)
    xyz = xyz @ mat[:3, :3].T + mat[:3, 3]
    triangles = [tuple(t.vertices) for t in mesh.loop_triangles]
    return BVHTree.FromPolygons(xyz.tolist(), triangles, all_triangles=True), float(xyz[:, 2].min())


def _planes(scene, rig, name, upright, offset=0.0):
    import bpy

    vertices = []
    faces = []
    for i in range(9):
        y = (8 * i if i else 0) * (-1 if upright else 1)
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        if i == 3:
            corners.append((-1.25, 0.25))
        if i == 5:
            corners.pop()
        start = len(vertices)
        for u, v in corners:
            vertices.append((offset + 0.25, y + u * 0.85, v) if upright else (u, y + v, 0.0))
        faces.append(tuple(range(start, len(vertices))))
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.parent = rig
    return obj


def _check_materials(worker, scene, rig):
    import bpy

    skin = _planes(scene, rig, "skin", False)
    cloth = _planes(scene, rig, "cloth", True)
    empty = _planes(scene, rig, "empty", True)
    # 試験は二枚目以降の四角形だけを交差させ、候補を詰め直した後の材質を調べます。
    for i in skin.data.polygons[0].vertices:
        skin.data.vertices[i].co.x += 10
    for obj in (cloth, empty):
        for vertex in obj.data.vertices:
            vertex.co.y += 16
        obj.data.update()
    base = bpy.data.materials.new("Base")
    skin.data.materials.append(base)
    skin.data.materials.append(base)
    skin.material_slots[1].link = "OBJECT"
    skin.material_slots[1].material = bpy.data.materials.new("Contour")
    skin.data.polygons[2].material_index = 1
    skin.data.update()
    cloth.data.materials.append(bpy.data.materials.new("Contour Trim"))
    options = {"frames": [1, 2], "parts": {"a": ["skin"], "b": ["cloth", "empty"]},
               "pairs": [["a", "b"]]}
    motion = {"rig": {"floor": 0.}}
    for z in (0., .05):
        cloth.location.z = z
        bpy.context.view_layer.update()
        raw = worker.mesh_audit(rig, motion, options)
        config = dict(options, outline_materials=["Contour", "Missing"])
        result = worker.mesh_audit(rig, motion, config)
        assert result["unmatched_outline_materials"] == ["Missing"]
        record = result["intersections"][0]
        breakdown = record["by_material"]
        assert all(item["frames"] == [1, 2] for item in breakdown.values())
        assert sum(v["triangle_pairs"] for v in breakdown.values()) == 2 * record["max_intersecting_triangles"]
        assert {k: v for k, v in record.items() if k != "by_material"} == raw["intersections"][0]
        if z == 0.:
            assert [breakdown[k]["triangle_pairs"] for k in ("surface", "outline", "unknown")] == [6, 6, 12]
            session = {"identity": {}, "folder": str(Path.cwd() / "material-parts"), "size": 1}
            assert worker.mesh_audit(rig, motion, config, session) == result
            assert worker.mesh_audit(rig, motion, config, session) == result
            camera = bpy.data.objects.new("Detail", bpy.data.cameras.new("Test"))
            scene.collection.objects.link(camera)
            camera.location.z = 5.
            extra = dict(config, contact_camera={"name": "Detail", "max_samples": 2})
            measured = worker.mesh_audit(rig, motion, extra)["intersections"][0]
            assert {k: v for k, v in measured.items() if k != "contact_view"} == record
            for row in measured["contact_view"]:
                assert row["triangle_pairs"] == 12 and len(row["samples"]) == 2
                assert all(s["triangles"][0] >= 2 for s in row["samples"])


def _check_contact_camera(worker):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def link(name, data):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        return obj

    def triangle(name, vertices):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], [(0, 1, 2)])
        mesh.update()
        return link(name, mesh)

    rig = link("Rig", bpy.data.armatures.new("Test"))
    a = triangle("A", [(-1, -1, 0), (1, -1, 0), (0, 1, 0)])
    b = triangle("B", [(-.6, -.4, -1), (.6, -.4, -1), (0, .4, 1)])
    a.parent = b.parent = rig
    # 処理は検査対象やリグの外にある遮蔽物も調べます。
    screen = triangle("Screen", [(-1, -1, 2), (1, -1, 2), (0, 1, 2)])
    cam = link("View", bpy.data.cameras.new("Test Camera"))
    cam.data.ortho_scale = 4.
    scene.camera = cam
    for frame, box, x in ((1, 0., 0.), (2, 3., 0.), (3, 3., 6.)):
        screen.location.x = box
        screen.keyframe_insert(data_path="location", frame=frame)
        cam.location = (x, 0., 4.)
        cam.keyframe_insert(data_path="location", frame=frame)

    motion = {"rig": {"floor": 0.}}
    options = {"frames": [1, 2, 3], "parts": {"a": ["A"], "b": ["B"]}, "pairs": [["a", "b"]]}
    raw = worker.mesh_audit(rig, motion, options)
    assert "contact_camera" not in raw and raw["intersections"][0]["frames"] == [1, 2, 3]
    config = dict(options, contact_camera={"name": "View"})
    for projection in ("PERSP", "ORTHO"):
        cam.data.type = projection
        report = worker.mesh_audit(rig, motion, config)
        record = report["intersections"][0]
        assert {k: v for k, v in record.items() if k != "contact_view"} == raw["intersections"][0]
        rows = record["contact_view"]
        assert all(r["camera_type"] == projection and r["active"] and r["triangle_pairs"] == 1 for r in rows)
        assert [r["status"] for r in rows] == ["nearer_face", "no_nearer_face", "outside"]
        blocked, clear, outside = [r["samples"][0] for r in rows]
        assert blocked["blocker"] == "Screen" and abs(blocked["gap"] - 2.) < 1.e-5
        np.testing.assert_allclose(clear["point"], [0., 0., 0.], atol=1.e-6)
        np.testing.assert_allclose(clear["uv"], [.5, .5], atol=1.e-6)
        assert outside["projection"] == "outside" and outside["occlusion"] == "not_tested"
    session = {"identity": {}, "folder": str(Path.cwd() / "camera-parts"), "size": 1}
    assert worker.mesh_audit(rig, motion, config, session) == report
    assert worker.mesh_audit(rig, motion, config, session) == report

    def sample():
        inspection = worker.mesh_audit(rig, motion, dict(config, frames=[1]))
        return inspection["intersections"][0]["contact_view"][0]

    scene.camera = link("Other", bpy.data.cameras.new("Other"))
    cam.data.clip_start = 3.
    result = sample()
    assert not result["active"] and result["status"] == "no_nearer_face"
    cam.data.clip_start = .1
    scene.render.use_border = True
    scene.render.border_min_x = .8
    assert sample()["status"] == "outside"
    scene.render.use_border = False
    screen.hide_render = True
    hidden = sample()
    assert hidden["status"] == "unknown" and hidden["samples"][0]["reason"] == "blocker_hidden_for_render"
    cam.data.type = "PANO"
    assert sample()["samples"][0]["reason"] == "unsupported_camera"
    for name in ("Screen", "Missing"):
        try:
            worker.mesh_audit(rig, motion, dict(options, contact_camera={"name": name}))
        except ValueError as exc:
            assert "contact_camera.name" in str(exc)
        else:
            raise AssertionError("検査処理はカメラとして使えない物体名を受け入れました。")


def _run():
    import bpy
    from mathutils.bvhtree import BVHTree

    w = _worker()
    helper = w.sibling("meshcheck")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rig = bpy.data.objects.new("rig", bpy.data.armatures.new("test"))
    scene.collection.objects.link(rig)
    a = _planes(scene, rig, "a", False)
    b = _planes(scene, rig, "b", True)
    c = _planes(scene, rig, "c", True, 4.0)
    bpy.context.view_layer.update()
    rows = []

    def compare(target):
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        lhs, _ = _reference(a, graph)
        rhs, z = _reference(target, graph)
        expected = len(lhs.overlap(rhs))
        direct = len(BVHTree.FromObject(a, graph).overlap(BVHTree.FromObject(target, graph)))
        result = helper._Mesh(a, graph, BVHTree).count(helper._Mesh(target, graph, BVHTree))
        assert result == expected
        rows.append([expected, direct, result])
        return z

    compare(b)
    assert rows[0][0] >= 2
    c.location.x = -4.0
    compare(c)
    assert rows[-1][0] > 0
    b.location.x = 3.75
    compare(b)
    assert rows[-1][0] == 0
    b.location = (0.1, 0.0, -0.1)
    b.rotation_euler = (0.17, -0.4, 0.2)
    b.scale = (-0.6, 1.7, 0.7)
    z = compare(b)
    assert rows[-1][0] > 0
    b.keyframe_insert(data_path="location", frame=1)
    b.location.x += 7.0
    b.keyframe_insert(data_path="location", frame=3)
    motion = {"rig": {"floor": 0.025}, "contact": {"l": [True, False, False]}}
    opts = {"frames": [1, 3], "parts": {"left": ["a"], "right": ["b"]}, "pairs": [["left", "right"]]}
    opts["soles"] = {"l": ["b"]}
    scene.frame_set(2, subframe=0.25)
    full = w.mesh_audit(rig, motion, opts)
    fast = w.mesh_audit(rig, motion, dict(opts, isolate_parts=True))
    assert fast["warnings"] and fast["isolated_meshes"] == 1
    assert not c.hide_viewport
    assert scene.frame_current == 2 and scene.frame_subframe == 0.25
    assert all(full[key] == fast[key] for key in full)
    assert full["intersections"][0]["frames"] == [1]
    assert full["intersections"][0]["max_intersecting_triangles"] == rows[-1][0]
    assert abs(full["soles"]["l"]["min_height"] - (z - 0.025)) < 1e-6
    tri = a.data.loop_triangles
    for i in (0, 3, 5, 8):
        actual = helper._face_triangles(a.data, {i})
        expected = [tuple(t.vertices) for t in tri if t.polygon_index == i]
        np.testing.assert_array_equal(actual, expected)
    # 処理は三角形だけの部品でも、四角形や五角形の分割前と同じ交差組数を返します。
    t1 = _planes(scene, rig, "triangle_a", False)
    t2 = _planes(scene, rig, "triangle_b", True)
    for obj in (t1, t2):
        source = obj.data
        mesh = bpy.data.meshes.new("triangles")
        mesh.from_pydata(
            [v.co[:] for v in source.vertices], [], [t.vertices[:] for t in source.loop_triangles]
        )
        mesh.update()
        obj.data = mesh
    a = t1
    compare(t2)
    assert rows[-1] == [rows[0][0]] * 3
    _check_materials(w, scene, rig)
    _check_contact_camera(w)
    print(json.dumps({"counts": rows, "blender": bpy.app.version_string}))


def test_blender_coordinates_and_polygon_counts(tmp_path):
    import pytest

    from astra_dance.bridge import blender_path

    try:
        command = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    args = [
        command,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "13",
        "--python",
        str(Path(__file__).resolve()),
    ]
    completed = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, timeout=120, check=False)
    output = (completed.stdout + completed.stderr).decode("utf-8", "replace")
    assert completed.returncode == 0, output
    assert '"counts"' in output


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    _run()
