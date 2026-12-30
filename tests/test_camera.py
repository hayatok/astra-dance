"""試験は計画の撮影区間と、投影後の顔、手足の代表点を照合します。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from astra_dance.camera import camera_track,check_camera
from astra_dance.io import read
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from test_schema import validator


def test_reply_example(rig):
    root=Path(__file__).parents[1]/"examples/reply"
    score,intent=[read(root/(k+".json")) for k in ("score","intent")]
    validator("score").validate(score)
    validator("intent").validate(intent)
    p=plan_choreography(score,intent)
    validator("plan").validate(p)
    m=generate_motion(p,rig)
    assert m["frames"]==609
    for size in ((1920,1080),(1080,1920),(800,800)):
        report=check_camera(m,*size)
        assert len(report["shots"])==len(intent["shots"])
        assert not [q for q in report['issues'] if q['code']!='near_face']


def test_shot_coordinates(score,rig):
    shots=[dict(beat=0,mode="full",angle=[-21.,11.],tilt=0),dict(beat=4,mode="portrait",span=.35)]
    p=plan_choreography(score,dict(shots=shots))
    m=generate_motion(p,rig)
    rows=camera_track(m,600,600)
    assert rows['eye'].shape==(m['frames'],3)
    cut=rows['shots'][1]['frames'][0]
    assert rows['shots'][0]['frames'][1]+1==cut
    assert m['beat'][cut-1]>=4
    assert np.linalg.norm(rows['eye'][cut-1]-rows['eye'][cut-2])>rig['height']*.5
    assert np.max(np.abs(rows['eye'][:cut-1,2]-rows['center'][:cut-1,2]))<1e-8
    assert not set(p["score"])-score.keys()


def test_detect_deliberate_crop(score,rig):
    def report(protect):
        p=plan_choreography(score,dict(shots=[dict(beat=0,mode='full',span=.28,follow=0.,protect=protect)]))
        return check_camera(generate_motion(p,rig))
    assert any(q['code']=="feet" for q in report(False)["issues"])
    assert not any(q['code']=="feet" for q in report(True)["issues"])


@pytest.mark.parametrize("settings",[dict(mode="eyes"),dict(beat=.25),dict(tilt=[4,30]),dict(center=[1]),dict(protect=2),dict(angle='30'),dict(follow=1.2)])
def test_reject_shots(score,settings):
    with pytest.raises(ValueError):
        plan_choreography(score,dict(shots=[{"beat":0,"mode":"full",**settings}]))


def test_settle_keeps_steps(score,rig):
    a=plan_choreography(score,dict(cues=[dict(beat=8,hold=.5)]))
    b=deepcopy(a)
    next(k for k in b['hands'] if k['beat']==8)['settle']=.75
    before,after=[generate_motion(p,rig) for p in [a,b]]
    for key in ["pelvis","l_foot","r_foot"]:
        np.testing.assert_array_equal(before["positions"][key],after["positions"][key])
    x=before["positions"]["r_hand"]-after["positions"]["r_hand"]
    assert np.max(np.linalg.norm(x,axis=1))>.005
    assert not np.any(x[np.abs(before["beat"]-8)>2.5])
    with pytest.raises(ValueError):
        plan_choreography(score,dict(cues=[dict(beat=8,settle=-1.)]))


@pytest.mark.parametrize("view,angle", [("front",0),("back",180),("side",90),("three",32)])
def test_fit_uses_both_dancers(rig,score,view,angle):
    from astra_dance.camera import fit_camera
    m=generate_motion(plan_choreography(score),rig)
    other=deepcopy(m)
    for x in other["positions"].values():
        x[:,0]-=1.
        x[:,1]-=.5
    height=rig["height"]
    scene=fit_camera([m,other],740,792,view=view)
    assert scene['motions']==2
    assert scene['aspect']==[740,792]
    scale=scene['height']*1.75
    a=np.deg2rad(angle)
    toward=np.array([np.sin(a)*scale,-np.cos(a)*scale,.063])
    right=np.array([np.cos(a),np.sin(a),0])
    unit=toward/np.linalg.norm(toward)
    up=np.cross(unit,right)
    for take in (m,other):
        for key in ("l_tip","r_tip","l_heel","r_ball","head","pelvis"):
            pts=take["positions"][key]/height-scene["center"]-toward
            assert np.all(np.abs(pts@right)*3.5/(-pts@unit)<740/792)
            assert np.all(np.abs(pts@up)*3.5/(-pts@unit)<1.)


def test_mismatched_frame(rig,score,tmp_path):
    from astra_dance.camera import fit_camera
    from astra_dance.production import render_preview
    m=generate_motion(plan_choreography(score),rig)
    frame=fit_camera([m])
    with pytest.raises(ValueError,match="縦横比"):
        render_preview(m,tmp_path/"out.png",model="unused.blend",framing=frame,width=600)
    with pytest.raises(ValueError,match="方向"):
        render_preview(m,tmp_path/"out.png",model="unused.blend",framing=frame,views=["side"])
    for wrong in ([], [m]):
        with pytest.raises(ValueError):
            fit_camera(wrong,margin=.51 if wrong else 0)
