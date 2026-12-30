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


@pytest.mark.parametrize("s,direction",[("l",1),("r",-1),("l",-1),("r",1)])
def test_step_turn_support_and_world_positions(rig,s,direction):
    from astra_dance.rig import Skeleton
    turn=dict(mode="travel",beat=1.,duration=2.4,side=s,direction=direction,height=.085)
    other="r" if s=="l" else "l"
    sign=1. if s=="l" else -1.
    p=exercise(spins=[turn],footprints=[
        dict(side=other,beat=5.5,x=.36*sign,front=.18),
        dict(side=s,beat=7.,x=.67*sign,front=.29)])
    p["stance"]={"l":[.156,.02,2],"r":[-.156,.02,-2]}
    pristine=deepcopy(p)
    validator("plan").validate(p)
    m=generate_motion(p,rig,fps=60)
    validate_motion(m)
    assert pristine==p
    l=Skeleton(rig).leg
    assert np.all(m['contact'][s][:67])
    assert not np.any(m["contact"][other][32:66])
    assert np.all(m['contact'][other][66:102])
    assert not np.any(m['contact'][s][68:102])
    for foot,a,b in [(s,28,67),(other,66,108)]:
        pos=m['positions'][foot+"_ball"][a:b]
        np.testing.assert_allclose(pos-pos[0],0.,atol=3.e-6)
        assert np.all(m["pivot"][foot][a:b]==1)
    assert .46 < sign*(m['positions'][s+'_foot'][138,0]-m["positions"][s+"_foot"][0,0])/l < 1.
    for foot,x,y in [(other,.36,-.18),(s,.67,-.29)]:
        np.testing.assert_allclose(m["positions"][foot+"_foot"][-1,:2]/l,[sign*x,y],atol=1.e-6)
    assert not {"slide","float","cache","target"} & set(evaluate(m)["summary"]["counts"])


def test_travel_pair_returns_to_start(rig):
    steps=[dict(mode="travel",beat=1.,duration=2.2,side="l",direction=1,prepare=.62,recover=.6),
           dict(mode="travel",beat=4.4,duration=2.2,side="r",direction=-1,prepare=.6)]
    p=exercise(spins=steps)
    m=generate_motion(p,rig,fps=48)
    validate_motion(m)
    for s in "lr":
        foot=m["positions"][s+"_foot"]
        np.testing.assert_allclose(foot[0],foot[-1],atol=2.e-6)
        assert np.all(m['contact']['l']|m['contact']['r'])


def test_travel_limits(rig):
    from jsonschema.exceptions import ValidationError
    base=dict(mode="travel",beat=2,side="r")
    for invalid in (dict(mode="trip"),dict(pitch=0.),dict(height=.25),dict(height=.001)):
        p=exercise()
        p["spins"]=[{**base,**invalid}]
        with pytest.raises(ValueError):
            validate_plan(p)
        with pytest.raises(ValidationError):
            validator("plan").validate(p)
    p=exercise(spins=[base])
    p["stage_radius"]=.52
    with pytest.raises(ValueError,match="舞台"):
        generate_motion(p,rig)
    p["stage_radius"]=1.7
    p["stance"]["l"][0]=.66
    with pytest.raises(ValueError,match="距離"):
        generate_motion(p,rig)


@pytest.mark.parametrize("lead",["l","r"])
@pytest.mark.parametrize("manual",[False,True])
def test_span_targets_between_shoes_preserve_world_steps(rig, lead, manual):
    from astra_dance.rig import Skeleton
    sign=1 if lead=="l" else -1
    mark=dict(mode="travel",beat=2.6,duration=2.,side=lead,pivot_span=.295)
    steps=[dict(side="r",beat=.89,x=-.163,front=.15,yaw=-11),
           dict(side="l",beat=1.68,x=.213,front=.15,yaw=16)] if manual else []
    steps.extend([dict(side="r",beat=6.4,x=.58*sign-.18,front=.23),
                  dict(side="l",beat=7.4,x=.58*sign+.15,front=.32)])
    plan=exercise(spins=[mark],footprints=steps)
    validator("plan").validate(plan)
    original=deepcopy(plan)
    m=generate_motion(plan,rig,fps=60)
    assert plan==original
    validate_motion(m)
    L=Skeleton(rig).leg
    for s in "lr":
        track=m["positions"][s+"_foot"][:,:2]/L
        np.testing.assert_allclose(track[167]-track[53],[sign*.59,0],atol=1.e-5)
    for step in steps[-2:]:
        np.testing.assert_allclose(m["positions"][step["side"]+"_foot"][-1,:2]/L,
                                   [step["x"],-step["front"]],atol=1.e-5)


def test_span_rejects_ambiguous_step(rig):
    from jsonschema.exceptions import ValidationError
    base=dict(mode="travel",beat=2.,side="r",pivot_span=.27)
    for override in [dict(mode="single"),dict(pivot_span=.13),dict(pivot_span=.521)]:
        p=exercise()
        p["spins"]=[{**base, **override}]
        with pytest.raises(ValueError):
            validate_plan(p)
        with pytest.raises(ValidationError):
            validator("plan").validate(p)
    p=exercise(spins=[base],footprints=[dict(side="l",beat=.8,x=.17,front=.21)])
    with pytest.raises(ValueError,match="両足"):
        generate_motion(p,rig)


@pytest.mark.parametrize("weighted",[False,True])
def test_calibrated_pivot_feeds_next_step(weighted):
    from astra_dance.rig import Skeleton
    from test_pivot_fit import rigged
    rig=rigged()
    if not weighted:
        for foot in rig["sole_profile"].values():
            foot["pivot_samples"]=[row[:3]+[0.] for row in foot.pop("samples")]
            foot["status"]="rigid"
    leg=Skeleton(rig).leg
    turn=dict(mode="travel",beat=2.6,duration=2.,side="l",pivot_span=.305)
    steps=[dict(side="r",beat=6.4,x=.42,front=.23),dict(side="l",beat=7.4,x=.73,front=.32)]
    p=exercise(spins=[turn],footprints=steps)
    m=generate_motion(p,rig)
    validate_motion(m)
    for step in steps:
        track=m["positions"][step["side"]+"_foot"][:,:2]/leg
        # すねと足首の両方が靴を動かす場合は、処理が足首と靴の相対位置も変えます。
        np.testing.assert_allclose(track[83]-track[15],[.61,0.],atol=.002 if weighted else 1.e-5)
        np.testing.assert_allclose(track[-1],[step["x"],-step["front"]],atol=.004 if weighted else 1.e-5)


@pytest.mark.parametrize("side",["l","r"])
@pytest.mark.parametrize("fps",[30,60])
def test_moving_jump_in_seconds(rig,side,fps):
    from astra_dance.rig import Skeleton
    sign=1 if side=="l" else -1
    mark=dict(beat=3,trail=side,air=.4,release=.15,delay=.42,tuck_peak=.62,roll=15,
              travel=[.37*sign,.13],tuck=.189)
    steps=[dict(beat=5.1,side="r",x=-.03,front=.18),dict(beat=6.6,side="l",x=.316,front=.09)]
    p=exercise(jumps=[mark],footprints=steps)
    validator("plan").validate(p)
    m=generate_motion(p,rig,fps=fps)
    validate_motion(m)
    leg=Skeleton(rig).leg
    for s in "lr":
        first=2.45 if s==side else 2.6
        last=3.42 if s==side else 3.
        time=m["beat"]
        np.testing.assert_array_equal(m["contact"][s][time<4.],
                                      ((time<=first)|(time>=last))[time<4.])
        x=m["positions"][s+"_foot"][:,:2]/leg
        np.testing.assert_allclose(x[round(2.1*fps)]-x[0],[sign*.37,-.13],atol=2.e-6)
        step=next(q for q in steps if q["side"]==s)
        np.testing.assert_allclose(x[-1],[step["x"],-step["front"]],atol=2.e-6)
    assert not {"slide","float","underground","cache"} & evaluate(m)["summary"]["counts"].keys()


def test_jump_before_and_after_travel_turn(rig):
    from astra_dance.rig import Skeleton
    j=[dict(beat=1.4,travel=[.31,.015],air=.38,prepare=.54,recover=.45),
       dict(beat=6.4,travel=[.21,-.015],air=.38,prepare=.52,recover=.59)]
    p=exercise(jumps=j,spins=[dict(mode="travel",beat=2.64,duration=2.1,side="r",
                                 pivot_span=.26,prepare=.55,recover=.56)])
    m=generate_motion(p,rig)
    validate_motion(m)
    for s in "lr":
        leg=Skeleton(rig).leg
        x=m["positions"][s+"_foot"][:,:2]/leg
        np.testing.assert_allclose(x[30]-x[0],[.31,-.015],atol=1.e-6)
        np.testing.assert_allclose(x[-1],x[0],atol=1.e-6)


@pytest.mark.parametrize("jump_x",[-.18,.18])
def test_turn_span_after_only_one_foot_takes_a_step_after_jump(rig,jump_x):
    from astra_dance.rig import Skeleton
    p=exercise(jumps=[dict(beat=2.22,travel=[jump_x,.081],air=.36,prepare=.51,recover=.46)],
               footprints=[dict(beat=.85,side="r",x=-.18,front=.073,yaw=0),
                           dict(beat=3.59,side="l",x=.28+jump_x,front=.154,yaw=0)],
               spins=[dict(mode="travel",beat=4.41,duration=2.12,side="l",
                           pivot_span=.315,prepare=.59,recover=.55)])
    m=generate_motion(p,rig)
    validate_motion(m)
    leg=Skeleton(rig).leg
    for side in "lr":
        x=m["positions"][side+"_foot"][:,:2]/leg
        np.testing.assert_allclose(x[-1]-x[59],[.63,0.],atol=1.e-6)


def test_moving_jump_limits(rig):
    from jsonschema.exceptions import ValidationError
    raw=dict(beat=3,trail="l",air=.4,roll=9.)
    for edit in [dict(release=.4),dict(tuck_peak=.7),dict(travel=[.3]),dict(travel=[.75,0.])]:
        p=exercise()
        p["jumps"]=[{**raw,**edit}]
        with pytest.raises(ValueError):
            validate_plan(p)
        with pytest.raises(ValidationError):
            validator("plan").validate(p)
    for edit in [dict(travel=[.7,.7]),dict(release=.3,prepare=.32),dict(release=.1,trail=None)]:
        with pytest.raises(ValueError):
            exercise(jumps=[{**raw,**edit}])
    p=exercise(jumps=[dict(**raw,travel=[.69,0.])])
    with pytest.raises(ValueError,match="滞空"):
        generate_motion(p,rig)
    p=exercise(jumps=[dict(**raw,travel=[.42,0.])])
    p["stage_radius"]=.53
    with pytest.raises(ValueError,match="舞台"):
        generate_motion(p,rig)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_jump_opens_then_closes_with_return_to_world_coordinates(rig, fps):
    from astra_dance.rig import Skeleton

    opening = dict(width=.925, facing=11., turnout=21., stagger=-.046)
    steps = [dict(beat=6.56, side="l", x=.284, front=.355),
             dict(beat=7.62, side="r", x=-.313, front=.058)]
    p = exercise(jumps=[
        dict(beat=2., air=.412, roll=12., landing=opening, travel=[.13, -.09]),
        dict(beat=4., air=.417, roll=16., landing=dict(width=.23, turnout=4.)),
    ], footprints=steps)
    validator("plan").validate(p)
    original = deepcopy(p)
    m = generate_motion(p, rig, fps=fps)
    assert original == p
    validate_motion(m)
    leg = Skeleton(rig).leg
    angle = np.deg2rad(11.)
    c, s = np.cos(angle), np.sin(angle)
    half = .5 * (np.array([[c, -s], [s, c]]) @ [.925, .046])
    for side, sign in (("l", 1), ("r", -1)):
        x = m["positions"][side + "_foot"][:, :2] / leg
        np.testing.assert_allclose(x[round(1.31 * fps)], [.14, .04] + sign * half, atol=2.e-5)
        np.testing.assert_allclose(x[round(2.44 * fps)], [.14 + sign * .115, .04], atol=2.e-5)
        step = next(q for q in steps if q["side"] == side)
        np.testing.assert_allclose(x[-1], [step["x"], -step["front"]], atol=2.e-5)
    assert not {"slide", "underground"} & evaluate(m)["summary"]["counts"].keys()


@pytest.mark.parametrize("landing", [None, {}, {"width": .09}, {"width": .45, "stagger": .68},
                                     {"width": .65, "turnout": 65}, {"width": .6, "direction": 3}])
def test_invalid_landing_shape(landing):
    from jsonschema.exceptions import ValidationError

    p=exercise()
    p["jumps"]=[dict(beat=2., landing=landing)]
    with pytest.raises(ValueError):
        validate_plan(p)
    with pytest.raises(ValidationError):
        validator("plan").validate(p)


def test_landing_shape_guard(rig):
    with pytest.raises(ValueError):
        exercise(jumps=[dict(beat=2., landing=dict(width=1.07, stagger=.5))])
    for keys in [dict(air=.18, landing=dict(width=1.04)),
                 dict(landing=dict(width=.52, facing=116.))]:
        p=exercise(jumps=[dict(beat=2., **keys)])
        with pytest.raises(ValueError):
            generate_motion(p,rig)
    p=exercise(jumps=[dict(beat=2., landing=dict(width=.56))],
               footprints=[dict(beat=2.39, side="l", x=.24, front=.12,air=.82)])
    with pytest.raises(ValueError, match="跳躍"):
        generate_motion(p,rig)


def test_air_curves_reach_their_targets_with_no_reversal():
    from astra_dance.jump import _cross_air, _fold_air

    samples = np.linspace(0., 1., 2001)
    lateral = _cross_air(samples)
    fold = _fold_air(samples)
    assert np.all(np.diff(lateral) >= 0.)
    assert np.all(np.diff(fold[:1001]) >= 0.)
    np.testing.assert_allclose(lateral, 1. - lateral[::-1], atol=1.e-12)
    np.testing.assert_allclose(fold, fold[::-1], atol=1.e-12)
    np.testing.assert_allclose(lateral[::1000], [0., .5, 1.])
    np.testing.assert_allclose(fold[::1000], [0., 1., 0.])
    for values in (fold, lateral):
        np.testing.assert_allclose(values[2], 8. * values[1])
        assert abs(values[1001] - 2. * values[1000] + values[999]) < .00002


@pytest.mark.parametrize("fps", [24, 60, 120])
def test_flight_correction_stays_local(rig, fps):
    changed = exercise(jumps=[dict(beat=4., air=.41, prepare=.72, recover=.74,
                             landing=dict(width=.82, turnout=12.), travel=[.16, .12])])
    m = generate_motion(changed, rig, fps=fps)
    original = generate_motion(exercise(), rig, fps=fps)
    early = np.asarray(m["beat"]) < 2.2
    np.testing.assert_allclose(np.asarray(m["root"])[early], np.asarray(original["root"])[early], atol=1.e-6)
    assert np.all(np.isfinite(m["root"]))
    validate_motion(m)
