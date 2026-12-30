"""試験処理は簡易描画の画像保存、対象選択、色、投影と異常終了後の復元を確認します。"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from astra_dance import quicklook


def test_rgba_orientation_and_existing_file(tmp_path):
    pixels = np.arange(3 * 4 * 4, dtype=np.uint8).reshape(3, 4, 4)
    path = tmp_path / "test.png"
    assert quicklook._save(path, pixels) == 1
    assert quicklook._save(path, pixels + 100) == 0
    with Image.open(path) as image:
        assert image.mode == "RGBA"
        np.testing.assert_array_equal(image, pixels[::-1])


def test_multiple_views_resume_without_gpu(tmp_path):
    opts = {"folder": str(tmp_path), "frames": [1, 2, 1]}
    cameras = {"side": "a", "front": "b"}
    (tmp_path / "front-000001.png").touch()
    jobs = list(quicklook._todo(cameras, opts))
    assert jobs == [
        (1, [("a", tmp_path / "side-000001.png")]),
        (2, [("a", tmp_path / "side-000002.png"), ("b", tmp_path / "front-000002.png")]),
    ]
    for _, views in jobs:
        for _, path in views:
            path.touch()
    for _ in range(2):
        assert quicklook.preview(None, None, None, cameras, opts) == 0
    assert len(opts["warnings"]) == len(set(opts["warnings"])) == 2
    assert all("EEVEE" in text for text in opts["warnings"])


def test_selection_keeps_skinned_and_parented_parts():
    rig = object()
    obj = SimpleNamespace(
        type="MESH", hide_render=False, hide_viewport=False, find_armature=lambda: rig, parent=None
    )
    assert quicklook._subject(obj, rig)
    obj.find_armature = lambda: None
    assert not quicklook._subject(obj, rig)
    obj.parent = SimpleNamespace(parent=rig)
    assert quicklook._subject(obj, rig)
    obj.hide_render = True
    assert not quicklook._subject(obj, rig)
    obj.hide_render = False
    obj.hide_viewport = True
    assert not quicklook._subject(obj, rig)


def test_projection_uses_world_origin_and_ignores_feet_behind_view():
    motion = {
        "rig": {"height": 2.0, "front": [1, 0, 0], "origin": [0.1, -0.2, 0.0]},
        "positions": {
            "l_heel": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.35]],
            "l_ball": [[0.0, -0.2, 0.0], [0.2, -0.2, 0.35]],
        },
    }
    first, heel, ball = quicklook._foot(motion, "l", 1, np.eye(4))
    second, heel_up, ball_up = quicklook._foot(motion, "l", 2, np.eye(4))
    assert first == pytest.approx((0.6, 0.4, 1.0, 1.0))
    assert heel[:3] == pytest.approx((0.55, 0.4, 0.0))
    assert ball[:3] == pytest.approx((0.65, 0.4, 0.0))
    assert second[:2] == pytest.approx((0.6, 0.5))
    assert 0 < second[2] < first[2]
    assert (heel_up[2], ball_up[2]) == pytest.approx((0.175, 0.175))
    assert not np.any(quicklook._foot(motion, "l", 1, -np.eye(4)))


def test_material_slots_cover_all_corners():
    colors = [[1, 0, 0, 1], [0, 1, 0, 1]]
    faces = {"material_index": [1, 0], "loop_total": [3, 4]}
    mesh = SimpleNamespace(
        color_attributes=SimpleNamespace(render_color_index=-1, active_color=None),
        materials=[SimpleNamespace(node_tree=None, diffuse_color=c) for c in colors],
    )

    class Polygons:
        def __len__(self):
            return 2

        def foreach_get(self, name, dest):
            dest[:] = faces[name]

    mesh.polygons = Polygons()
    out = np.empty((7, 4), np.float32)
    assert quicklook._corners(mesh, None)
    quicklook._paint(mesh, out, None)
    np.testing.assert_array_equal(out[:, :3], [[0, 1, 0]] * 3 + [[1, 0, 0]] * 4)
    assert np.all(out[:, 3] == 0)


def test_texture_takes_priority_over_vertex_colors():
    marker = object()
    lookup = {"color": [0.3, 0.2, 0.1, 0.8] * 3, "vector": [0.7, 0.45] * 3}

    def fetch(key, out):
        out[:] = lookup[key]

    table = SimpleNamespace(foreach_get=fetch)
    layer = SimpleNamespace(domain="POINT", data=table)
    mesh = SimpleNamespace(
        color_attributes=SimpleNamespace(render_color_index=-1, active_color=layer),
        uv_layers=SimpleNamespace(active=SimpleNamespace(uv=table)),
        materials=[],
    )
    out = np.empty((3, 4), np.float32)
    assert not quicklook._corners(mesh, None)
    quicklook._paint(mesh, out, None)
    np.testing.assert_allclose(out, [[0.3, 0.2, 0.1, 1.0]] * 3)
    assert quicklook._corners(mesh, marker)
    quicklook._paint(mesh, out, marker)
    np.testing.assert_allclose(out, [[0.7, 0.45, 0.0, 0.0]] * 3)


def test_restore_after_render_failure(monkeypatch, tmp_path):
    rig = object()
    modifiers = [
        SimpleNamespace(type="SUBSURF", show_viewport=True),
        SimpleNamespace(type="ARMATURE", show_viewport=True),
        SimpleNamespace(type="SOLIDIFY", show_viewport=False),
    ]
    obj = SimpleNamespace(
        type="MESH", hide_render=False, hide_viewport=False, find_armature=lambda: rig, modifiers=modifiers
    )
    scene = SimpleNamespace(
        objects=[obj],
        render=SimpleNamespace(resolution_x=640, resolution_y=480),
        frame_current=24,
        frame_subframe=0.5,
    )

    def set_frame(value, subframe=0.0):
        scene.frame_current, scene.frame_subframe = value, subframe

    def draw(*args):
        assert [mod.show_viewport for mod in modifiers] == [False, True, False]
        scene.frame_set(77)
        raise RuntimeError("試験処理が描画の中断を再現しました。")

    scene.frame_set = set_frame
    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace(app=SimpleNamespace(background=True)))
    gpu = SimpleNamespace(init=lambda: None, capabilities=SimpleNamespace(max_texture_size_get=lambda: 8192))
    monkeypatch.setitem(sys.modules, "gpu", gpu)
    monkeypatch.setattr(quicklook, "_render", draw)
    with pytest.raises(RuntimeError, match="中断"):
        quicklook.preview(rig, {}, scene, {"front": None}, {"frames": [1], "folder": tmp_path})
    assert [mod.show_viewport for mod in modifiers] == [True, True, False]
    assert (scene.frame_current, scene.frame_subframe) == (24, 0.5)


def test_detect_changed_topology():
    group = object.__new__(quicklook._Group)
    mesh = SimpleNamespace(vertices=[1, 2, 3, 4], loops=[1, 2, 3], polygons=[1])
    obj = SimpleNamespace(evaluated_get=lambda graph: SimpleNamespace(matrix_world=np.eye(4), data=mesh))
    group.parts = [(obj, np.empty((3, 3)), None, None, 1, 3)]
    with pytest.raises(ValueError, match="頂点数"):
        group.update(None, None)
