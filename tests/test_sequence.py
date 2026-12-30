"""試験は左右の入れ替え、動きの引用、関節の時間差と独立した足の経路を確認します。"""

from copy import deepcopy

import numpy as np
import pytest

from astra_dance.io import fingerprint
from astra_dance.motion import generate_motion, validate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography, validate_plan
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton
from test_schema import validator


@pytest.fixture
def block():
    return {
        "stance":{"l":[.18,.06,16],"r":[-.21,-.05,-12]},
        "style":"kpop","gestures":{"slash":[.811,.211,.46,.4,-12,-4,.05]},
        "sequences":{
            "A":{"beats":4,"hands":[[0,"lockup","rest"],[1.5,"slash","center",.25,{"settle":.8,"r_delay":.1,"l_line":.92}],
                                     [2.75,"angle","drift",0,{"flow":.66,"l_arc":[.1,.05,.18]}]],
                 "steps":[[1.8,"l",.28,.05,23,1.15,.26,[.24,.15],21,.36]],
                 "body":[dict(beat=0,heading=0),dict(beat=1.5,lean=10,heading=8,gaze=-12,pelvis=-9,drop=.11,pulse=.5)]},
            "B":{"beats":4,"hands":[[0,"pocket","guard"],[2,"wave","ear"]]}
        },
        "arrangement":["A",{"use":"B","steps":"A","body":"A","mirror":True,"offset":[-.105,.09]}]
    }


@pytest.fixture
def music():
    sc=make_score(120,8)
    sc["sections"]=[dict(role="chorus",start=0,end=8,name="A",energy=.8)]
    return sc


def valid(b):
    b["gestures"]["lockup"]=[-.1,.403,-.03]
    return b


def test_layers_and_purity(block,music,rig):
    valid(block)
    before=deepcopy(block)
    p=plan_choreography(music,block)
    assert p==plan_choreography(music,block) and before==block
    assert p['phrases'][1]['motif']=="B"
    assert p['hands'][3]['r']=="pocket"
    assert p['hands'][1]['l']==block["gestures"]["slash"]
    assert p["footprints"][1]["side"]=="r"
    assert p["footprints"][1]["x"]==pytest.approx(-.385)
    assert p["footprints"][1]["front"]==pytest.approx(.14)
    assert p["footprints"][1]["swing"]==[-.24,.15]
    assert p["body"][-1]["heading"]==-8 and p["body"][-1]["gaze"]==12
    assert p["body"][-1]["pelvis"]==9
    validator("intent").validate(block)
    validator("plan").validate(p)
    m=generate_motion(p,rig,fps=40)
    validate_motion(m)
    L=Skeleton(rig).leg
    l=m["targets"]["l_foot"]
    np.testing.assert_allclose(l[0,:2]/L,[.18,-.06],atol=1e-6)
    assert np.max(l[:,0]/L)>.43
    assert np.max(l[:,2]-l[0,2])>.25*L
    assert abs(np.argmax(l[:,2])/20-(.65+1.15*.36))<.05
    assert evaluate(m)['metrics']['l_slide_mm']<.01


def test_mirror_exchanges_channels(block,music):
    p=plan_choreography(music,valid(block),variation=1)
    assert p["hands"][1]["l_delay"]==.1 and p["hands"][1]["r_line"]==.92
    assert p["hands"][2]["r_arc"]==[.1,.05,.18]
    assert p["stance"]["r"]==[-.18,.06,-16]
    assert p["footprints"][0]["yaw"]==-23


def test_change_only_arm(block,music,rig):
    p=plan_choreography(music,valid(block))
    m=generate_motion(p,rig)
    p["hands"][1].update(l_delay=.3,l_arc=[.11,.03,.2])
    alt=generate_motion(p,rig)
    for k in ["l_foot","r_foot","pelvis","l_shin","r_shin"]:
        np.testing.assert_array_equal(m["positions"][k],alt["positions"][k])
    assert np.max(abs(alt["positions"]["l_hand"]-m["positions"]["l_hand"]))>.02


def test_cue_and_independent_copy(block,music):
    valid(block)
    block['cues']=[{"beat":1.5,"l":"lockup","l_line":.8}]
    p=plan_choreography(music,block)
    assert p["hands"][1]["l"]==block["gestures"]["lockup"]
    assert p["hands"][1]["l_line"]==.8
    saved=fingerprint(p)
    block['gestures']['lockup'][0]=.102
    assert fingerprint(p)==saved


@pytest.mark.parametrize("change",[
    dict(arrangement=[]),dict(arrangement=['B']),dict(arrangement=['unknown','B']),
    dict(arrangement=[{'use':'A','mirror':'yes'},'B']),
    dict(arrangement=[{'use':'A','offset':'none'},'B']),
    dict(arrangement=[{'use':'A','turns':1.8},'B']),
    dict(arrangement=['B',{'use':'A','body':'x'}]),dict(motifs={}),
    dict(gestures={'rest':[1.,0.,0.]}),dict(cues=[dict(beat=1.12,r="wing")]),
    dict(stance={"l":[.12,.03,12],"r":[.12,.03,-12]}),
    dict(stance={"l":0}),dict(stance={"l":[3,3,0],"r":[-.18,0,0]})
])
def test_invalid_arrangement(music,block,change):
    with pytest.raises(ValueError):
        plan_choreography(music,valid(block)|change)


@pytest.mark.parametrize("change",[dict(r_arc=[.3,0]),dict(l_delay=.7),dict(flow=1.1),
                                      dict(r_line=1.2),dict(l_arc=[1.,0.,.04])])
def test_invalid_hand(music,block,change):
    p=plan_choreography(music,valid(block))
    p["hands"][0].update(change)
    with pytest.raises(ValueError):validate_plan(p)


def test_hand_time_order(music,block):
    p=plan_choreography(music,valid(block))
    p["hands"][0].update(l_delay=.5)
    p["hands"][1].update(beat=.6,l_delay=-.14)
    with pytest.raises(ValueError):validate_plan(p)


def test_mirror_rib_and_shoulder(block,music):
    valid(block)
    point=block["sequences"]["A"]["body"][1]
    point.update(rib_side=13,rib_front=-9,l_shrug=-5,r_shrug=9,r_protract=11)
    p=plan_choreography(music,block)
    validator("intent").validate(block)
    validator("plan").validate(p)
    last=p["body"][-1]
    assert last["rib_side"]==-13 and last["rib_front"]==-9
    assert last["l_shrug"]==9 and last["r_shrug"]==-5
    assert last["l_protract"]==11 and "r_protract" not in last
    for channel,value in (("rib_side",20),("rib_front",-22),("l_shrug",-15),("r_protract",22)):
        with pytest.raises(ValueError,match=channel):
            validate_plan({**p,"body":[dict(beat=1,**{channel:value})]})


def test_unspecified_isolation_is_neutral(block,music):
    from astra_dance.phrasing import sample

    block["sequences"]["A"]["body"][1].update(rib_front=10,r_shrug=17)
    block["arrangement"]=["A","B"]
    p=plan_choreography(music,valid(block))
    beats=np.arange(120)/15
    values=sample(p,beats,30)
    for key in ("rib_front","r_shrug"):
        assert values[key][23]>9
        assert np.max(abs(values[key][70:]))<1.e-6
    block["arrangement"]=["B","A"]
    values=sample(plan_choreography(music,block),beats,30)
    assert np.max(abs(values["rib_front"][:45]))<1.e-6


def test_spine_preserves_feet_and_head_orientation(block,music):
    from astra_dance.kinematics import reconstruct
    from astra_dance.rig import map_rig
    from conftest import mannequin

    rig=mannequin()
    bones=rig["bones"]
    for name in ("Neck","LeftCollar","RightCollar"):
        bones[name]["parent"]="Chest"
    bones["Chest"]=dict(bones["Spine"],head=[0.,0.,1.31],tail=[0.,0.,1.40],parent="Spine")
    rig=map_rig(rig)
    sk=Skeleton(rig)
    p=plan_choreography(music,valid(block))
    old=generate_motion(p,rig)
    p["body"][1].update(rib_side=12,rib_front=-10,l_shrug=10,r_protract=-10)
    new=generate_motion(p,rig)
    for part in ("l_foot","r_foot","pelvis","l_thigh","r_thigh"):
        np.testing.assert_array_equal(old["positions"][part],new["positions"][part])
    def deltas(m):
        return reconstruct(sk,m["root"],m["rotations"],m["fps"]).delta
    a,b=map(deltas,(old,new))
    for bone in ("Chest","Head"):
        np.testing.assert_allclose(a[bone],b[bone],atol=1.e-6)
    for bone in ("Spine","LeftCollar","RightCollar"):
        assert np.max(abs(a[bone]-b[bone]))>.06
    assert np.max(abs(new["positions"]["head"]-old["positions"]["head"]))>.025


def test_single_spine_uses_only_collar_channels(block,music,rig):
    p=plan_choreography(music,valid(block))
    old=generate_motion(p,rig)
    p["body"][1].update(rib_side=12,rib_front=15)
    new=generate_motion(p,rig)
    np.testing.assert_array_equal(old["positions"]["head"],new["positions"]["head"])
    p["body"][1].update(r_shrug=17)
    raised=generate_motion(p,rig)
    assert np.max(raised["positions"]["r_upper_arm"][:,2]-old["positions"]["r_upper_arm"][:,2])>.02


@pytest.mark.parametrize("midpoint",[.35,.376,.441,.5,.538,.64,.65])
def test_step_clock(midpoint):
    from astra_dance.tracks import step_progress, smooth

    t=np.linspace(-.125,1.125,1001)
    y=step_progress(t,midpoint)
    assert step_progress(midpoint,midpoint)==pytest.approx(.5)
    assert np.min(np.diff(y))>=-1.e-12
    np.testing.assert_allclose(y,1.-step_progress(1.-t,1.-midpoint),atol=1.e-12)
    np.testing.assert_array_equal(step_progress(t),smooth(t))


def test_step_timing_changes_only_selected_aspects(block,music,rig):
    p=plan_choreography(music,valid(block))
    step=p["footprints"][0]
    step.update(air=1.2,swing=[0.,0.],apex=.4)
    # 一歩目は 0.6 拍で離地し、1.8 拍で着地します。試験では 60 fps で 36 枚の歩幅を測ります。
    def move():
        return generate_motion(p,rig,fps=60)
    base=move()
    step.update(midpoint=.625)
    delayed=move()
    a=base["targets"]["l_foot"]
    b=delayed["targets"]["l_foot"]
    np.testing.assert_array_equal(a[:,2],b[:,2])
    np.testing.assert_array_equal(a[:19],b[:19])
    np.testing.assert_array_equal(a[54:],b[54:])
    assert b[36,0]<a[36,0]
    assert np.argmax(b[:,2])==32
    step["transfer"]=.63
    weighted=move()
    assert np.max(abs(delayed["root"]-weighted["root"]))>.001
    step["inset"]=.058
    np.testing.assert_array_equal(weighted["root"],move()["root"])
    step["inset"]=-.03
    outer=move()
    assert np.min(outer["root"][:,0]-weighted["root"][:,0])<-.025
    for s in "lr":
        np.testing.assert_array_equal(outer["targets"][s+"_foot"],weighted["targets"][s+"_foot"])
        np.testing.assert_array_equal(delayed["targets"][s+"_foot"],weighted["targets"][s+"_foot"])
        np.testing.assert_array_equal(delayed["contact"][s],weighted["contact"][s])
    validator("plan").validate(p)
    block["sequences"]["A"]["steps"]=[step]
    validator("intent").validate(block)
    for name,val in [("transfer",.71),("midpoint",.3),("transfer",False),("inset",-.1),("inset",True)]:
        with pytest.raises(ValueError,match=name):
            validate_plan(dict(p,footprints=[{**step,name:val}]))

def test_variation_mirrors_sway_together_with_landings(block,music,rig):
    valid(block)
    block["sequences"]["A"]["steps"]=[dict(
        beat=1.8,side="l",x=.28,front=.05,yaw=23,air=1.15,lift=.26,
        swing=[.24,.15],pitch=21,apex=.36,inset=-.04,transfer=.61,midpoint=.57)]
    pair=[generate_motion(plan_choreography(music,block,variation=v),rig) for v in (0,1)]
    for name in ("pelvis","l_thigh","l_foot","r_shin","head","l_upper_arm"):
        opposite={"l_":"r_","r_":"l_"}.get(name[:2],name[:2])+name[2:]
        a=pair[0]["positions"][name]
        b=pair[1]["positions"][opposite]
        np.testing.assert_allclose(a*[-1.,1.,1.],b,atol=1e-5)


def test_toe_load(block,music,rig):
    valid(block)
    s=block["sequences"]["A"]
    s["heel_lifts"]=[dict(side="r",beat=2.6,hold=.4,rise=.6,fall=.65,angle=28.)]
    s["body"][-1].update(drop=.35,knee_plane=1.)
    p=plan_choreography(music,block)
    validator("intent").validate(block)
    validator("plan").validate(p)
    assert p["heel_lifts"][1]==dict(side="l",beat=6.6,hold=.4,rise=.6,fall=.65,angle=28.)
    m=generate_motion(p,rig,fps=40)
    validate_motion(m)
    for side,at in (("r",2.6),("l",6.6)):
        active=(m["beat"]>at-.6+1e-6)&(m["beat"]<at+1.05-1e-6)
        assert np.all(m['contact'][side][active])
        np.testing.assert_array_equal(m['pivot'][side]==1,active)
        ball=m['positions'][side+"_ball"][active]
        np.testing.assert_allclose(ball-ball[0],0.,atol=2.e-6)
        assert m['positions'][side+"_heel"][active,2].max()>.07
    plain=deepcopy(p)
    for cue in plain["body"]:
        cue.pop("knee_plane",None)
    before=generate_motion(plain,rig,fps=40)
    for s in "lr":
        for part in ("foot","shin","ball"):
            name=s+"_"+part
            np.testing.assert_allclose(before["positions"][name],m["positions"][name],atol=2.e-6)
    assert np.max(abs(before["rotations"]["LeftShin"]-m["rotations"]["LeftShin"]))>.01


@pytest.mark.parametrize("bad",[
    None, [0], [{"beat":2.9}], [dict(side="l",beat=2.2)],
    [dict(side="l",beat=2.8,angle=51)], [dict(side="l",beat=2.8,hold=0.)],
    [dict(side="r",beat=3.,rise=True)], [dict(side="r",beat=3.,foo=1)],
    [dict(side="r",beat=.49)], [dict(side="r",beat=7.8)],
    [dict(side="r",beat=2.8),dict(side="r",beat=3.9)]
])
def test_invalid_heel_timing(music,block,bad):
    valid(block)
    block["heel_lifts"]=bad
    with pytest.raises(ValueError):
        plan_choreography(music,block)


def test_toe_load_overlaps(block,music):
    p=plan_choreography(music,valid(block))
    p["heel_lifts"]=[dict(beat=2.49,side="l")]
    validate_plan(p)
    with pytest.raises(ValueError):
        validate_plan(dict(p,jumps=[dict(beat=3.)]))
    with pytest.raises(ValueError):
        validate_plan(dict(p,spins=[dict(beat=2.7,side="r")]))
    p["footprints"][0]["roll"]=[0.,-8.]
    with pytest.raises(ValueError):
        validate_plan(p)


def test_built_in_landing_cannot_lift_heel(music,rig):
    from astra_dance.tracks import _landings
    p=plan_choreography(music,{"style":"kpop"})
    _,events=_landings(p,Skeleton(rig))
    s,a,b,*_=events[1]
    p["heel_lifts"]=[dict(side=s,beat=(a+b)/2)]
    with pytest.raises(ValueError,match="同じ足"):
        generate_motion(p,rig)


def test_mirror_displacement_and_trailing_leg(block,music,rig):
    valid(block)
    block["sequences"]["A"].pop("steps")
    block["sequences"]["A"]["jumps"]=[dict(beat=2,air=.39,trail="l",release=.1,delay=.27,
                                          travel=[.355,.023],tuck_peak=.6)]
    original=deepcopy(block)
    p=plan_choreography(music,block)
    assert block==original
    assert [q["trail"] for q in p["jumps"]]==["l","r"]
    assert [q["travel"] for q in p["jumps"]]==[[.355,.023],[-.355,.023]]
    validate_motion(generate_motion(p,rig))


def test_mirror_jump_placement(block,music,rig):
    block["sequences"]["A"].pop("steps")
    block["sequences"]["A"]["jumps"]=[
        dict(beat=2.,air=.438,landing=dict(width=.72,stagger=-.113,facing=12,turnout=21))]
    valid(block)
    initial=deepcopy(block)
    plan=plan_choreography(music,block)
    assert block==initial
    assert plan["jumps"][1]["landing"]==dict(width=.72,stagger=.113,facing=-12,turnout=21)
    validate_motion(generate_motion(plan,rig))


def test_swivel_changes_elbow_but_preserves_wrist_targets(music, block, rig):
    valid(block)
    plan = plan_choreography(music, block)
    base = generate_motion(plan, rig)
    body = block["sequences"]["A"]["body"]
    body[0].update(l_swivel=22., r_swivel=-9.)
    body[1].update(l_swivel=-16., r_swivel=8.)
    validator("intent").validate(block)
    edited = plan_choreography(music, block)
    validator("plan").validate(edited)
    second = next(q for q in edited["body"] if q["beat"] == 4.)
    assert (second["l_swivel"], second["r_swivel"]) == (-9., 22.)
    test = generate_motion(edited, rig)
    validate_motion(test)
    for side in "lr":
        np.testing.assert_array_equal(base["positions"][side + "_foot"],test["positions"][side + "_foot"])
        np.testing.assert_allclose(base["targets"][side + "_hand"],test["targets"][side + "_hand"])
        diff = test["positions"][side + "_forearm"] - base["positions"][side + "_forearm"]
        assert np.linalg.norm(diff, axis=1).max() > .012 * Skeleton(rig).leg
    body[0]["l_swivel"] = 61
    with pytest.raises(ValueError, match="l_swivel"):
        plan_choreography(music, block)
