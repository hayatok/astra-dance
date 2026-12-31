"""試験はエージェントが受け取る JSON と、既存の入力や結果の保持を確認します。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from astra_dance import cli,production
from astra_dance.io import write,read
from astra_dance.review import decide
from astra_dance.validation import KINDS


@pytest.fixture()
def invoke(tmp_path,monkeypatch,capsys,rig):
    monkeypatch.chdir(tmp_path)
    write("rig.json",rig)
    def run(*args,code=0):
        rc=cli.main([str(x) for x in args])
        log=capsys.readouterr()
        assert rc==code,(args,log)
        out=json.loads(log.err if code==2 else log.out)
        assert out["ok"]==(rc==0)
        return out
    return run


def test_music_to_report(invoke):
    invoke("analyze-music","--bpm",122,"--beats",12,"-o","sc.json")
    invoke("plan-choreography","sc.json","-o","p.json")
    result=invoke("generate-motion","p.json","rig.json","-o","motion.json")
    assert result["frames"]==178
    invoke("evaluate","motion.json","-o","ev.json")
    invoke("refine","motion.json","--report","ev.json","-o","b.json")
    invoke("retarget","b.json","rig.json","-o","c.json")
    invoke("evaluate","c.json","-o","e.json")
    assert invoke("compare","ev.json","e.json")["same_sampling"]
    assert invoke("diagnose","e.json","--limit","0")["items"]==[]
    invoke("check-camera","b.json","-o","shots.json")
    assert invoke("validate","shots.json")["kind"]=="camera"
    assert invoke("validate","p.json")["valid"]
    assert invoke("validate","b.json")["valid"]
    invoke("render-preview","b.json","--problems","e.json","-o","focus.png","--width",440,"--height",540)
    assert Path("focus.png").stat().st_size>1000


def test_round_trip_selection(invoke,monkeypatch,rig):
    monkeypatch.setattr(cli,"_inspect",lambda a:rig)
    out=invoke("run","model.glb","--bpm",122,"--beats",12,"--preview","none","--export","none","-o","d")
    assert "animation" not in out["files"]
    assert Path("d/motion.json").is_file()
    accepted=out.get("refinement",{}).get("accepted")
    if accepted:
        assert read("d/comparison.json")["accepted"]
        assert Path("d/before.motion.json").exists()
    invoke("run","model.glb","--bpm",122,"--beats",12,"--preview","none","--export","none","-o","d",code=2)
    before=read("d/report.json")
    same=decide(before,before)
    assert not same["accepted"]
    altered=deepcopy(before)
    altered["choreography"]["hand_travel_legs"]=0.
    altered["summary"]["counts"]={}
    assert not decide(before,altered)["accepted"]
    invoke("run","model.glb","--bpm",122,"--beats",12,"--no-auto-refine","--preview","none","--export","none","-o","d2")
    assert "comparison.json" not in [p.name for p in Path('d2').iterdir()]


def test_unsupported(invoke,monkeypatch,rig):
    monkeypatch.setattr(cli,"_inspect",lambda a:dict(rig,ready=False))
    invoke("inspect-rig","a.blend","-o","r.json",code=3)
    assert not read("r.json")["ready"]
    invoke("run","a.blend","--bpm",120,"--beats",4,"-o","bad",code=3)
    assert Path("bad/rig.json").is_file()
    assert not Path("bad/motion.json").exists()


@pytest.mark.parametrize("name",KINDS)
def test_schema(invoke,name):
    d=invoke("schema",name)
    assert d["$schema"].endswith("2020-12/schema")


@pytest.mark.parametrize("cmd",[
    [],["not-supported"],["inspect-rig","missing.glb","-o","try.json"],
    ["analyze-music","--bpm","0","--beats","8","-o","try.json"],
    ["analyze-music","--bpm","nan","--beats","4","-o","try.json"],
    ["analyze-music","--beats","8","-o","try.json"],
    ["analyze-music","--audio","missing.wav","--beats","8","-o","try.json"],
    ["plan-choreography","rig.json","-o","try.json"],
    ["generate-motion","rig.json","rig.json","-o","try.json"],
    ["validate","missing.json"],
    ["schema","bad"],
])
def test_error_json(invoke,cmd):
    assert invoke(*cmd,code=2)["message"]
    assert not Path("try.json").exists()


def test_existing_data(invoke):
    p=Path("rig.json")
    s=hashlib.sha256(p.read_bytes()).hexdigest()
    result=invoke("analyze-music","--bpm",120,"--beats",8,"-o",p,code=2)
    assert result["error"]=="exists"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==s


@pytest.mark.parametrize("key",["0","1:9","5:3","3:6:0","1.3","1,","1:3:4:5","a"])
def test_frame_errors(key):
    with pytest.raises(ValueError):
        cli._range(key,8)
    assert cli._range("2:6:2,7",8)==[2,4,6,7]


def test_cli_blender_flags(invoke,monkeypatch,rig):
    monkeypatch.setattr(cli,"_inspect",lambda a:rig)
    def save(model,motion,dest,**kw):
        assert kw["camera"]=="mv"
        assert kw["studio"]
        assert Path(motion).exists()
        return dict(blender="test",output=str(dest),frames=60,verification={"samples":12,"max_error_mm":.001})
    monkeypatch.setattr(production,"apply_motion",save)
    out=invoke("run","demo.glb","--beats",4,"--bpm",120,"--camera","mv","--preview","none","-o","run")
    assert out["files"]["camera"]=="camera.json"
    assert read("run/verification.json")["frames"]==60
    assert out["coverage"]["camera"]=="tested" and out["coverage"]["applied"]=="partial"
    assert read("run/report.json")["coverage"]["applied"]["max_mm"]==.001


def test_ctrl_c_returns_json(monkeypatch,capsys):
    def interrupted(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli,"dispatch",interrupted)
    assert cli.main(["audit-mesh","m.json","d.glb","--track-soles","--resume-dir","checking","-o","a.json"])==130
    result=json.loads(capsys.readouterr().err)
    assert result["error"]=="interrupted" and "再開" in result["message"]


@pytest.mark.parametrize("style", ["daylight", "runway"])
def test_stage_for_preview_and_editable_scene(invoke,monkeypatch,rig,style):
    monkeypatch.setattr(cli,"_inspect",lambda a:rig)
    both=[]
    def apply(model,motion,dest,**kwargs):
        both.append(kwargs["studio"])
        return dict(blender="test",output=str(dest),frames=60)
    def render(motion,dest,**kwargs):
        both.append(kwargs["studio"])
    monkeypatch.setattr(production,"apply_motion",apply)
    monkeypatch.setattr(production,"render_preview",render)
    invoke("run","demo.blend","--bpm",120,"--beats",4,"--stage",style,"--preview","sheet","-o","take")
    assert both==[style,style]
    invoke("run","demo.blend","--bpm",120,"--beats",4,"--stage",style,"--no-studio","-o","take2",code=2)
    with pytest.raises(ValueError,match="舞台"):
        production._studio(style,"quick")


def test_camera_fit_and_surface(invoke,monkeypatch,rig):
    monkeypatch.setattr(cli,"_inspect",lambda a:rig)
    invoke("run","demo.glb","--bpm",116,"--beats",8,"--preview","none","--export","none","-o","project")
    motion="project/motion.json"
    assert invoke("fit-camera",motion,motion,"-o","view.json")["motions"]==2
    invoke("audit-mesh",motion,"demo.glb","-o","bad.json",code=2)
    def simulation(*args,**kwargs):
        assert kwargs["audit"]["track_soles"]
        return {"mesh":{"intersections":[],"samples":1,"soles":{},"tracked_soles":{"l":{"confidence":"high","trace":[{"frame":1,"height":0.}]}}}}
    monkeypatch.setattr(production,"_apply",simulation)
    result=invoke("audit-mesh",motion,"demo.glb","--track-soles","--frames","1","-o","sole.json")
    assert "trace" not in result["tracked_soles"]["l"]
    assert read("sole.json")["mesh"]["tracked_soles"]["l"]["trace"]
    invoke("evaluate",motion,"--audit","sole.json","-o","result.json")


def test_study_sound_and_shape(invoke):
    invoke("analyze-music","--bpm",120,"--offset",.2,"--beats",8,"-o","sc.json")
    invoke("plan-choreography","sc.json","-o","p.json")
    invoke("generate-motion","p.json","rig.json","-o","motion.json")
    study=invoke("study-music","motion.json","--start",0,"--end",4,"--limit",3)
    assert study["source"]=="score"
    assert study["frames"]==[7,66]
    assert 0<len(study["observations"])<=3
    shape=invoke("study-shape","motion.json")
    assert shape["beats"]==[0,8]
    assert shape["frames"]==[7,126]
    invoke("study-music","motion.json","--limit",0,code=2)
    invoke("study-music","motion.json","--start",4,"--end",4,code=2)


def test_design_shots_and_edited_proposal(invoke):
    invoke("analyze-music","--bpm",120,"--beats",16,"-o","sc.json")
    invoke("plan-choreography","sc.json","-o","p.json")
    invoke("generate-motion","p.json","rig.json","-o","m.json")
    write("brief.json",dict(focus="full",pace="flow"))
    args=["design-shots","m.json","-o","proposal.json","--brief","brief.json"]
    invoke(*args,"--motion-out","proposal.json",code=2)
    assert not Path("proposal.json").exists()
    out=invoke(*args,"--motion-out","take.json","--width",960,"--height",540)
    m,updated=read("m.json"),read("take.json")
    assert updated["rotations"]==m["rotations"]
    assert out["width"]==960
    proposal=read("proposal.json")
    assert updated["plan"]["shots"]==proposal["shots"]
    proposal["shots"][0]["angle"]=9.
    write("manual.json",proposal)
    out=invoke("design-shots","m.json","--proposal","manual.json","-o","edited.json","--motion-out","cut.json")
    assert out["width"]==960
    assert read("cut.json")["plan"]["shots"][0]["angle"]==9.
    invoke("check-camera","cut.json","--width",960,"--height",540)


def test_support_height_and_trace(invoke):
    invoke("analyze-music","--bpm",120,"--beats",8,"-o","score.json")
    invoke("plan-choreography","score.json","-o","plan.json")
    invoke("generate-motion","plan.json","rig.json","-o","motion.json")
    args=["inspect-support","motion.json"]
    brief=invoke(*args,"-o","support.json")
    assert brief["frames"]==120
    assert "trace" not in read("support.json")
    details=invoke(*args,"--height-m",1.65,"--details","-o","traced.json")
    assert details["height_m"]==1.65
    assert "trace" not in details
    assert len(read("traced.json")["trace"]["usable"])==120
    invoke(*args,"--height-m",-1,"-o","bad.json",code=2)
    assert not Path("bad.json").exists()


def test_leg_clearance_details(invoke):
    invoke("analyze-music","--bpm",120,"--beats",8,"-o","score.json")
    invoke("plan-choreography","score.json","-o","plan.json")
    invoke("generate-motion","plan.json","rig.json","-o","motion.json")
    args=["inspect-legs","motion.json"]
    brief=invoke(*args,"--limit",0,"-o","legs.json")
    assert read("legs.json")["issues"]==[]
    invoke(*args,"--all","-o","full.json")
    report=read("full.json")
    assert len(report["issues"])==brief["reviews"]
    assert report["schema"]=="astra.leg_space/1"
    invoke(*args,"--limit",-1,"-o","wrong.json",code=2)
    assert not Path("wrong.json").exists()


def test_support_edits_and_leg_audit(invoke,monkeypatch):
    from astra_dance import leg_space
    invoke("analyze-music","--bpm",120,"--beats",8,"-o","sc.json")
    invoke("plan-choreography","sc.json","-o","p.json")
    invoke("generate-motion","p.json","rig.json","-o","m.json")
    before=read("m.json")
    args=["propose-support","m.json","--start",1,"--end",6]
    info=invoke(*args,"-o","proposal.json")
    proposal=read("proposal.json")
    assert info["candidates"]==len(proposal["candidates"])
    assert info["range_frames"]==[16,91]
    invoke(*args,"--limit",0,"-o","bad.json",code=2)
    invoke("apply-support","m.json","proposal.json","--candidate",0,"-o","bad.json",code=2)
    assert not Path("bad.json").exists()
    def audit(model,m,*,frames,blender):
        assert frames==[3,5,7,10]
        assert model==Path("scene.blend") and m==before
        return {"summary":{"intersecting_frames":2,"pairs":1}}
    monkeypatch.setattr(leg_space,"audit_legs",audit)
    out=invoke("audit-legs","m.json","scene.blend","--frames","3:7:2,10","-o","contact.json")
    assert out["intersecting_frames"]==2 and out["pairs"]==1
    assert before==read("m.json")
