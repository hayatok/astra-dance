"""試験は同じ動作で、固定カメラの設定と自動修正前の評価を再利用した結果を照合します。"""

import pytest

from astra_dance import cli, production, quality, refine
from astra_dance.camera import check_camera, fit_camera
from astra_dance.io import fingerprint, read, write
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography


@pytest.fixture
def motion(rig, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return generate_motion(plan_choreography(make_score(120, 4)), rig)


def test_preview_keeps_camera_settings(motion, monkeypatch):
    write("motion.json", motion)
    write("fixed.json", fit_camera([motion], 540, 640, view="three"))
    write("legacy.json", {"height": 1.4})
    write("camera.json", check_camera(motion, 960, 540))

    def settings(*args, **options):
        return options["views"], options["width"], options["height"]

    monkeypatch.setattr(production, "render_preview", settings)
    parser = cli._parser()

    def preview(*args):
        return cli.dispatch(parser.parse_args([
            "render-preview", "motion.json", "--model", "model.blend", "-o", "test.png", *args,
        ]))

    assert preview("--framing", "fixed.json") == ("three", 540, 640)
    assert preview("--framing", "fixed.json", "--views", "side", "--width", "1080",
                   "--height", "1280") == ("side", 1080, 1280)
    assert preview("--framing", "legacy.json") == preview() == ("front", 720, 900)
    assert preview("--problems", "camera.json") == ("mv", 960, 540)


def test_auto_refine_evaluates_each_motion_once(motion, monkeypatch):
    # 試験は左手の記録と骨格から求める位置に差を作り、修正する区間を確保します。
    motion["positions"]["l_hand"][9][0] += .2
    write("motion.json", motion)
    expected = fingerprint(refine.refine(motion))
    evaluate = quality.evaluate
    calls = []

    def measure(data, **kwargs):
        calls.append(fingerprint(data))
        return evaluate(data, **kwargs)

    monkeypatch.setattr(quality, "evaluate", measure)
    monkeypatch.setattr(refine, "evaluate", measure)
    parser = cli._parser()
    args = ["refine", "motion.json", "--fix", "auto", "-o", "revised.json"]
    with pytest.raises(ValueError, match="--report"):
        cli.dispatch(parser.parse_args([*args, "--problem", "1"]))
    result = cli.dispatch(parser.parse_args(args))
    assert result["new_changes"] == 1 and result["increased"] == {}
    assert fingerprint(read("revised.json")) == expected
    assert calls == [fingerprint(motion), expected]
