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
