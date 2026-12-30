"""開発者は、簡易描画の変更前後に同じ場所へ画像を追加しないことを確認します。"""
import pytest
from PIL import Image

from astra_dance import production
from astra_dance.io import read,write
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography


def test_quick_renderer_version(rig,score,tmp_path,monkeypatch):
    m=generate_motion(plan_choreography(score),rig)
    model=tmp_path/"actor.blend"
    model.write_bytes(b"model")
    cache=tmp_path/"images"
    renders=[]

    def mock(model,motion,*,preview,**_):
        renders.append(preview["frames"])
        for i in preview["frames"]:
            Image.new("RGB",(preview["width"],preview["height"])).save(
                production._frame_path(preview["folder"],"front",i))

    monkeypatch.setattr(production,"_apply",mock)
    def screen(i,label):
        production.render_preview(m,tmp_path/label,model=model,cache=cache,engine="quick",
                                  frames=[i],width=320,height=240)
    screen(1,"first.png")
    screen(1,"copy.png")
    assert renders==[[1]]
    path=cache/"manifest.json"
    stamp=read(path)
    assert stamp.pop("quick_revision")==2
    path.unlink()
    write(path,stamp)
    with pytest.raises(ValueError,match="--cache"):
        screen(2,"later.png")
    assert renders==[[1]]
    assert read(path)==stamp
