"""試験は跳躍の滞空、回転の支点、顔の向きと、別の動作との境界を確認します。"""

from copy import deepcopy

import numpy as np
import pytest

from astra_dance.camera import camera_track
from astra_dance.io import fingerprint
from astra_dance.motion import generate_motion,refresh,retarget,validate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography,validate_plan
from astra_dance.quality import evaluate
from astra_dance.spin import phase
from test_schema import validator


def exercise(**fields):
    score=make_score(120,8)
    score["sections"]=[dict(role="chorus",start=0,end=8,name="A",energy=.8)]
    intent=dict(style="jazz",footwork="sway",stance={"l":[.18,.05,5],"r":[-.16,.05,-6]},**fields)
    return plan_choreography(score,intent)


def test_air_and_weight(rig):
    plan=exercise(jumps=[dict(beat=3,air=.4,trail='r',delay=.3,roll=12)])
    m=generate_motion(plan,rig,fps=60)
    validate_motion(m)
    assert np.all(m['contact']['l'][79:90]==0)
    assert np.all(m['contact']['r'][79:99]==0)
    assert np.all(m['contact']['l'][90:]==1)
    assert m['positions']['r_foot'][90,2]>m['positions']['l_foot'][90,2]
    assert m["root"][90,0]>0
    assert np.all(m["pivot"]["l"][90:94]==1)
    assert not np.any(m["pivot"]["r"][90:98])
    report=evaluate(m)
    assert report["metrics"]["airborne_fraction"]==pytest.approx(11/240)
    assert report["timing"]["landing"]["n"]==2
    assert report["timing"]["landing"]["absolute_p90_beats"]<.07
    assert not {q["code"] for q in report["issues"]}&{"float","slide","underground","cache"}
    assert np.max(np.abs(np.array(refresh(m)['root'])-m['root']))<1.e-6


def test_jump_scale(rig):
    plan=exercise(jumps=[dict(beat=3,air=.4,tuck=0)])
    r=deepcopy(rig)
    r["unit_scale"]=2.0
    raw=generate_motion(plan,rig,fps=60)
    half=generate_motion(plan,r,fps=60)
    assert raw["root"][84,2]-half["root"][84,2]==pytest.approx(9.80665*.2**2/16,abs=1.e-6)
    r["unit_scale"]=.001
    with pytest.raises(ValueError,match="単位倍率"):
        generate_motion(plan,r)


def test_turn_phase():
    x=np.linspace(-.15,1.15,501)
    y=phase(x)
    np.testing.assert_allclose(y+y[::-1],1.,atol=1.e-7)
    assert np.all(y[x<=0]==0)
    assert np.all(y[x>=1]==1)
    assert np.all(np.diff(y)>=0.)
    assert np.max(np.abs(np.diff(y,2)))<.0001


@pytest.mark.parametrize("side,direction",[("l",1),("r",-1)])
def test_spot_changes_head_only(rig,side,direction):
    shots=[{"mode":"full","beat":0}]
    def make(spot):
        return generate_motion(exercise(spins=[dict(beat=2,duration=2.5,side=side,direction=direction,spot=spot)],shots=shots),rig,fps=60)
    a,b=make(.0),make(.91)
    assert np.allclose(a['root'],b['root'])
    np.testing.assert_array_equal(a['contact'][side],b['contact'][side])
    np.testing.assert_allclose(a['positions'][side+'_foot'],b['positions'][side+'_foot'],atol=1e-6)
    np.testing.assert_allclose(a['positions']['l_hand'],b['positions']['l_hand'],atol=1e-6)
    assert np.ptp(b["positions"][side+"_ball"][:,2])<1.e-5
    assert np.max(np.ptp(b['positions'][side+'_ball'],axis=0))<1.e-5
    assert np.all(b["contact"][side]==1)
    assert sum(b["contact"]["l" if side=="r" else "r"]==0)>75
    assert np.max(b["positions"][side+"_heel"][:,2])>.023
    assert camera_track(a)["shots"][0]["facing"]<camera_track(b)["shots"][0]["facing"]
    assert not [q for q in evaluate(b)["issues"] if q["code"] in ("cache","slide","underground","float")]
    validate_motion(b)
    r=retarget(b,rig)
    assert fingerprint(b)==fingerprint(r)


def test_ball_to_heel(rig):
    step=dict(beat=2,side='l',x=.24,front=.2,yaw=12,air=.8,lift=.12,roll=[14,-8],rock=.36)
    m=generate_motion(exercise(footprints=[step]),rig,fps=60)
    ball=m['positions']['l_ball']
    heel=m['positions']['l_heel']
    np.testing.assert_allclose(np.ptp(ball[:37],axis=0),0.,atol=1.e-5)
    np.testing.assert_allclose(np.ptp(heel[60:],axis=0),0.,atol=1.e-5)
    assert heel[36,2]>.02 and ball[60,2]>.017
    assert m["pivot"]["l"][36]==1
    assert m["pivot"]["l"][60]==-1
    assert not np.any(m["pivot"]["l"][37:60])
    validate_motion(m)
    m["pivot"]["l"][60]=0
    with pytest.raises(ValueError,match="接地点"):
        validate_motion(m)


def test_mirror_and_compose(rig):
    score=make_score(120,16)
    score['sections']=[dict(name='B',role='chorus',start=0,end=16,energy=.8)]
    motion=dict(hands=[[0,'wave','guard'],[5,"open","open"]],jumps=[dict(beat=1.75,trail='l',delay=.21)],spins=[dict(beat=3.75,side='r')])
    intent=dict(sequences={"line":motion},arrangement=["line",{"use":"line","mirror":True}])
    plan=plan_choreography(score,intent)
    assert plan['spins'][1]==dict(beat=11.75,side='l',direction=-1)
    assert plan["jumps"][1]["trail"]=="r"
    assert motion["spins"][0]==dict(beat=3.75,side='r')
    m=generate_motion(plan,rig)
    for name,item in [("intent",intent),("plan",plan),("motion",m)]:
        import json
        from astra_dance.io import encode
        validator(name).validate(json.loads(encode(item)))


@pytest.mark.parametrize("bad",[
    dict(spins="bad"),dict(spins=[dict(beat=4,side='q')]),
    dict(spins=[dict(beat=4,side='l',direction=False)]),
    dict(spins=[dict(beat=4,side='l',direction=0)]),
    dict(spins=[dict(beat=0,side='r')]),
    dict(spins=[dict(beat=2,side='l'),dict(beat=4.6,side='r')]),
    dict(spins=[dict(beat=2,side='l')],jumps=[dict(beat=2.25)]),
    dict(jumps=[dict(beat=2.4,delay=.3)]),
    dict(jumps=[dict(beat=2.4,delay=.65,trail="l",recover=.4)]),
    dict(jumps=[dict(beat=2.4),dict(beat=3)]),
    dict(jumps=[dict(beat=2.4,roll=27)]),
    dict(jumps=[dict(beat=.4)]),dict(jumps=[dict(beat=8)]),
    dict(jumps=[dict(beat=True)]),dict(jumps={}),
    dict(footprints=[dict(beat=2,side='l',x=.2,front=0,roll=[1])]),
    dict(footprints=[dict(beat=2,side='l',x=.2,front=0,rock=.2)]),
])
def test_wrong_sequence(bad):
    with pytest.raises(ValueError):
        validate_plan({**exercise(),**bad})


def test_no_conflicts(rig):
    step=dict(beat=2,side='l',x=.25,front=.1,roll=[12,-9],rock=.4)
    for more in [
        dict(jumps=[dict(beat=2.2)]),
        dict(spins=[dict(beat=2,side='l')]),
        dict(footprints=[step,dict(step,beat=3.15)]),
        dict(spins=[dict(beat=4,duration=1.25,side='r')]),
    ]:
        with pytest.raises(ValueError):
            generate_motion(exercise(**{"footprints":[step],**more}),rig)


def test_sleeve_review(rig):
    m=generate_motion(exercise(shots=[dict(mode='full',beat=0,angle=0,tilt=0)]),rig)
    p=m['positions']
    p["look"]=p["head"]+[0,-.2,0]
    p["l_forearm"]=p["face"]+[0,-.12,-.18]
    p["l_hand"]=p["face"]+[0,-.12,.18]
    p["l_tip"]=p["face"]+[0,-.12,.27]
    k=camera_track(m)["shots"][0]
    assert k["near_face_parts"]["l_forearm"]==[[1,m["frames"]]]
    assert "l_hand" not in k["near_face_parts"]
    p["look"]=p["head"]+[0,.2,0]
    k=camera_track(m)["shots"][0]
    assert k["facing"]==0. and not k["near_face"]


def test_old_sole_measurement_keeps_default_pivots(rig):
    from astra_dance.rig import Skeleton
    from astra_dance.rock import levers

    sk=Skeleton(rig)
    expected=levers(sk,"l")
    sk.rig["sole_profile"]={"l":{"status":"rigid"}}
    assert levers(sk,"l")==expected
    sk.rig["sole_profile"]["l"]["toe_lever"]=True
    with pytest.raises(ValueError):
        levers(sk,"l")


def test_speed_dependent_arm_does_not_move_feet(rig):
    plan=exercise()
    before=generate_motion(plan,rig,arm_filter="shoulder")
    after=generate_motion(plan,rig)
    assert after["settings"]["arm_filter"]=="adaptive"
    for side in "lr":
        assert np.array_equal(before["positions"][side+"_foot"],after["positions"][side+"_foot"])
    with pytest.raises(ValueError):
        generate_motion(plan,rig,arm_filter="random")
