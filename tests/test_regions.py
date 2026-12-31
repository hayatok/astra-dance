"""試験は掌と胴の面が同じ物体に属する場合と、検査できない場合を区別します。"""

from types import SimpleNamespace
import json
from pathlib import Path
import os
import subprocess
import pytest

from astra_dance import production, regions
from astra_dance.validation import validate


def test_weight_threshold_and_exclusion():
    selectors = {
        "hands": dict(objects=["Skin"], dominant_roles=["r_hand"], include_children=True,
                      exclude_groups=["Seam"], exclude_weight=.2),
        "thumb": dict(objects=["Skin"], vertex_groups=["Thumb"], min_weight=.6),
        "chest": dict(objects=["Skin"], dominant_bones=["Chest"], min_weight=.2),
    }
    names = ["Hand", "Thumb", "Chest", "Seam"]
    children = dict(Hand={"Thumb"}, Thumb=set(), Chest=set())
    selectors = {k: regions._indices(s, list(enumerate(names)), set(children), children, dict(r_hand="Hand"))
                 for k, s in selectors.items()}
    vertices = [SimpleNamespace(groups=[SimpleNamespace(group=i, weight=w) for i, w in enumerate(row)])
                for row in [[.3, .7, 0, .2], [0, .6, .4, 0], [.1, 0, .9, 0], [0, 0, 0, 0], [.5, 0, .5, 0]]]
    result = regions._masks(vertices, selectors, {0, 1, 2})
    assert result["hands"].tolist() == [False, True, False, False, False]
    assert result["thumb"].tolist() == [True, True, False, False, False]
    assert result["chest"].tolist() == [False, False, True, False, False]
    spec = dict(dominant_bones=["Thumb", "Hand"], include_shared_weights=True)
    regions.validate_parts({"hands": dict(objects=["Skin"], **spec)})
    hands = regions._indices(spec, list(enumerate(names)), set(children), children, {})
    joined = SimpleNamespace(groups=[SimpleNamespace(group=i, weight=.5) for i in (0, 1)])
    assert regions._masks([joined, vertices[-1]], {"hands": hands}, {0, 1, 2})["hands"].tolist() == [True, False]


def sample():
    return dict(parts={"hand": dict(objects=["skin"], dominant_bones=["Wrist"], include_children=True),
                       "chest": dict(objects=["skin"], vertex_groups=["Chest"], exclude_groups=["Seam"])},
                pairs=[["hand", "chest"]])


@pytest.mark.parametrize("options", [
    {"objects": []}, {"objects": ["A", "A"]}, {"min_weight": 2}, {"include_children": "no"},
    {"vertex_groups": []}, {"dominant_bones": 1}, {"include": True}, {"exclude_weight": 1.5},
    {"exclude_groups": ["Hem", "Hem"]}, {"min_weight": True}, {"dominant_roles": [""]},
])
def test_invalid_selector(options):
    cfg = sample()
    validate(cfg, "mesh_audit")
    cfg["parts"]["hand"].update(options)
    with pytest.raises(ValueError):
        validate(cfg, "mesh_audit")
    with pytest.raises(ValueError):
        regions.validate_parts(cfg["parts"])


def test_unrestricted_self_overlap_is_not_accepted(monkeypatch):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 4})
    cfg = sample()
    for other in (["skin"], {"objects": ["skin"]}, cfg["parts"]["hand"]):
        cfg["parts"]["chest"] = other
        with pytest.raises(ValueError, match="重複"):
            production.audit_mesh(None, None, cfg)


def test_blender_single_mesh(tmp_path):
    from astra_dance.bridge import blender_path

    try:
        cmd = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    worker = Path(production.__file__).parent
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    # Blender 側は開発用の pytest を読み込まずに同じ形状だけを作ります。
    args = [cmd, "-b", "--factory-startup", "--offline-mode", "--disable-autoexec", "--python-exit-code",
            "13", "--python", str(Path(__file__).with_name("regions_blender.py")), "--", str(worker)]
    res = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, timeout=120)
    assert res.returncode == 0, (res.stdout + res.stderr).decode("utf8", errors="replace")
    result = json.loads((tmp_path / "result.json").read_text("utf8"))
    a, b, c = result["intersections"]
    assert a["frames"] == [1, 2] and a["status"] == "tested"
    assert b["frames"] == [] and b["status"] == "tested"
    assert c["status"] == "untested" and c["samples"] == 0 and c["untested_frames"] == [1, 2, 3]
    assert result["regions"]["empty"]["missing"]["skin"] == ["NoGroup"]
    assert result["regions"]["chest"]["min_triangles"] == 1
    assert result["regions"]["with_seam"]["min_triangles"] == 2
