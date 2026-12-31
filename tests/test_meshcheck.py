"""試験処理は正式検査と予備検査の切り替え、座標変換、接地時刻を確認します。"""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest

from astra_dance import meshcheck, production


def _check(config):
    source = Path(meshcheck.__file__).with_name("schemas") / "mesh_audit.schema.json"
    jsonschema.validate(config, json.loads(source.read_text("utf-8")))


def test_formal_is_default_and_preview_is_explicit(monkeypatch):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 4})
    monkeypatch.setattr(production, "_apply", lambda *args, **kw: {"mesh": {"args": kw["audit"]}})
    config = {"soles": {"l": ["boot"]}, "frames": [3, 1], "track_soles": True}
    _check(config)

    def run(**options):
        return production.audit_mesh(None, None, dict(config, **options))["mesh"]

    default = run()
    assert default == run(isolate_parts=False)
    assert "isolate_parts" not in default["args"]
    preview = run(isolate_parts=True)
    assert preview["args"]["isolate_parts"] is True
    assert preview["args"]["track_soles"] is True
    assert preview["args"]["frames"] == [1, 3]
    assert preview["config_id"] != default["config_id"]
    _check(preview["args"])


@pytest.mark.parametrize("value", [True, 1, "true", None])
def test_invalid_isolation_request(monkeypatch, value):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 2})
    config = {"isolate_parts": value, "track_soles": True}
    if value is not True:
        config["soles"] = {"r": ["shoe"]}
    with pytest.raises(ValueError, match="isolate_parts"):
        production.audit_mesh(None, None, config)
    with pytest.raises(jsonschema.ValidationError):
        _check(config)


def test_repeated_objects_do_not_double_count(monkeypatch):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 2})
    config = {"parts": {"a": ["sleeve", "sleeve"], "b": ["coat"]}, "pairs": [["a", "b"]]}
    with pytest.raises(ValueError, match="重複"):
        production.audit_mesh(None, None, config)
    with pytest.raises(jsonschema.ValidationError):
        _check(config)


@pytest.mark.parametrize("value", [None, "Ink", [], ["  "], ["Ink", "Ink"]])
def test_outline_materials_require_distinct_names(monkeypatch, value):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 2})
    config = {"parts": {"a": ["skin"], "b": ["cloth"]}, "pairs": [["a", "b"]], "outline_materials": value}
    with pytest.raises(ValueError, match="outline_materials"):
        production.audit_mesh(None, None, config)
    with pytest.raises(jsonschema.ValidationError):
        _check(config)


def test_outline_materials_are_part_of_the_audit_settings(monkeypatch):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 2})
    monkeypatch.setattr(production, "_apply", lambda *args, **kw: {"mesh": kw["audit"]})
    config = {"track_soles": True, "outline_materials": ["Ink", "Border"]}
    with pytest.raises(ValueError, match="outline_materials"):
        production.audit_mesh(None, None, config)
    with pytest.raises(jsonschema.ValidationError):
        _check(config)
    config.update(parts={"a": ["skin"], "b": ["cloth"]}, pairs=[["a", "b"]])
    _check(config)
    first = production.audit_mesh(None, None, config)["mesh"]
    assert first["outline_materials"] == ["Border", "Ink"]
    config["outline_materials"].reverse()
    assert production.audit_mesh(None, None, config)["mesh"] == first
    config.pop("outline_materials")
    plain = production.audit_mesh(None, None, config)["mesh"]
    assert "outline_materials" not in plain and first["config_id"] != plain["config_id"]


def test_coordinates_use_transformed_positions():
    vertices = np.array([[0.0, 1.0, 0.5], [1.25, 2.0, 0.0]], np.float32)

    class Data:
        def __len__(self):
            return len(vertices)

        def foreach_get(self, key, out):
            assert key in {"co", "vector"}
            out[:] = vertices.ravel()

    layer = SimpleNamespace(domain="POINT", data=Data())
    mesh = SimpleNamespace(attributes={"position": layer}, vertices=Data())
    transform = np.array([[0, 2, 0, 1], [-3, 0, 0, 2], [0, 0, 0.1, -1], [0, 0, 0, 1]])
    np.testing.assert_array_equal(meshcheck._world(mesh, np.eye(4)), vertices)
    expected = [[3, 2, -0.95], [5, -1.75, -1]]
    np.testing.assert_allclose(meshcheck._world(mesh, transform), expected)
    mesh.attributes = {}
    np.testing.assert_allclose(meshcheck._world(mesh, transform), expected)


def test_contact_uses_selected_one_based_frames():
    result = meshcheck._clearance([1, 3, 6], [0.4, -0.15, 0.09], [0, 1, 0, 0, 0, 1])
    assert result["min_height"] == -0.15
    assert result["min_frame"] == 3
    assert result["max_abs_contact_height"] == 0.09
    assert result["trace"][-1] == {"frame": 6, "height": 0.09}
    assert meshcheck._clearance([2], [0.1], [1, 0])["max_abs_contact_height"] is None


def test_preview_restores_visibility_on_exception():
    def obj(name, hidden=False, locked=False):
        return SimpleNamespace(
            name=name, type="MESH", hide_viewport=hidden, is_property_readonly=lambda prop: locked
        )

    scene = SimpleNamespace(objects=[obj("keep"), obj("boot"), obj("old", True), obj("linked", locked=True)])

    def state():
        return [o.hide_viewport for o in scene.objects]

    before = state()
    with pytest.raises(RuntimeError), ExitStack() as stack:
        assert meshcheck._hide_others(scene, {"keep"}, stack) == 1
        assert state() == [False, True, True, False]
        raise RuntimeError("試験処理が予備検査の中断を再現しました。")
    assert state() == before


def test_inconsistent_triangle_order_requests_full_check():
    mesh = SimpleNamespace(
        polygons=[SimpleNamespace(loop_start=0, loop_total=3)],
        loop_triangles=[SimpleNamespace(polygon_index=1, vertices=[0, 1, 2])],
    )
    assert meshcheck._face_triangles(mesh, {0}) is None
    assert meshcheck._face_triangles(mesh, {-1}) is None
    assert meshcheck._face_triangles(mesh, {1}) is None


def test_missing_native_candidates_use_full_world_geometry():
    first, second = object.__new__(meshcheck._Mesh), object.__new__(meshcheck._Mesh)
    for part in (first, second):
        part.lo, part.hi = np.zeros(3), np.ones(3)
        part.identity = True
        part.mesh = SimpleNamespace(polygons=[1, 2])
        part._native = lambda: None
        part._full = lambda: SimpleNamespace(overlap=lambda other: [(1, 2), (2, 3)])
    assert first.count(second) == 2
    second.mesh.polygons = []
    assert first.count(second) == 0
