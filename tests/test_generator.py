from copy import deepcopy

import numpy as np
import pytest

from conftest import mannequin
from astra_dance.io import read, write, fingerprint
from astra_dance.kinematics import norm,from_quat
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography, STEPS,STYLES,validate_plan
from astra_dance.motion import generate_motion,validate_motion,refresh,retarget
from astra_dance.rig import map_rig,NEEDED,Skeleton


@pytest.mark.parametrize("named",[True,False])
@pytest.mark.parametrize("a_pose",[True,False])
def test_rig(named,a_pose):
    raw=mannequin(named=named,a_pose=a_pose,size=.65,turn=17)
    profile=map_rig(raw)
    assert profile["ready"] and set(NEEDED).issubset(profile["roles"])
    sk=Skeleton(profile)
    assert .55<sk.leg<.57
    assert sum(sk.arms['l'])==pytest.approx(.574*.65,abs=.003)
    assert sk.point("l_upper_arm")[0]>0
    assert sk.point("r_thigh")[0]<0


@pytest.mark.parametrize("style",STYLES)
def test_reproducible_motion(score,rig,tmp_path,style):
    cfg={"style":style}
    plan=plan_choreography(score,cfg)
    before=fingerprint({"plan":plan,"rig":rig})
    m=generate_motion(plan,rig)
    assert m["frames"]==251
    assert before==fingerprint({"plan":plan,"rig":rig})
    assert fingerprint(m)==fingerprint(generate_motion(plan,rig))
    path=write(tmp_path/"動作.json",m,False)
    with pytest.raises(FileExistsError):
        write(path,{})
    check=refresh(validate_motion(read(path)))
    for name,xyz in m["positions"].items():
        assert np.max(norm(check["positions"][name]-xyz))<3e-6
    for q in m['rotations'].values():
        assert np.min((q[1:]*q[:-1]).sum(axis=1))>=0
        assert np.allclose(norm(q),1.,atol=1e-6)


@pytest.mark.parametrize("step",STEPS)
def test_foot_plant(score,rig,step):
    plan=plan_choreography(score,{"footwork":step})
    m=generate_motion(plan,rig)
    assert np.min(m['contact']['l']+m['contact']['r'])==1+(step in ('sway','still'))
    for s in "lr":
        mask=m["contact"][s].astype(bool)
        for point in ("_ball","_heel"):
            p=m['positions'][s+point]
            assert abs(p[mask,2]).max()<1e-5
            assert norm(np.diff(p,axis=0))[mask[1:]&mask[:-1]].max()<1e-5


def test_retarget_proportions(score,rig):
    m=generate_motion(plan_choreography(score),rig)
    other=map_rig(mannequin(named=False,a_pose=True,leg=1.1,arm=.88,size=1.5,turn=20.))
    out=retarget(m,other)
    assert out['plan_id']==m['plan_id']
    assert out['frames']==m['frames']
    assert not set(out['rotations'])&set(m['rotations'])
    for s in "lr":
        assert np.array_equal(m['contact'][s],out['contact'][s])
        assert norm(out['positions'][s+"_foot"]-out['targets'][s+"_foot"]).max()<1e-5


def test_arms_independent(score,rig):
    plan=plan_choreography(score)
    a=generate_motion(plan,rig)
    plan["hands"][1].update(l="high",r=[.15,.5,.22])
    b=generate_motion(plan,rig)
    assert not np.array_equal(a['positions']['l_hand'],b['positions']['l_hand'])
    for k in ('l_foot','r_foot','pelvis','l_shin','r_shin'):
        assert np.array_equal(a['positions'][k],b['positions'][k])


def test_joint_change(score,rig):
    p=plan_choreography(score)
    m=generate_motion(p,rig)
    p["edits"]=[dict(joint='head',beat=5.,radius=1.,degrees=[0,14,3])]
    b=generate_motion(p,rig)
    diff=norm(from_quat(m['rotations']['Head'])-from_quat(b['rotations']['Head'])).max(axis=1)
    assert diff.max()>.12
    assert not np.any(diff[np.abs(m['beat']-5)>1.]>2e-6)


@pytest.mark.parametrize('beats',[1,2,3,4,5,7,9,10,12,22,25,64])
def test_short_final_phrase(rig,beats):
    p=plan_choreography(make_score(142,beats,offset=.25))
    assert len(generate_motion(p,rig,fps=24)['root'])==np.ceil(p["score"]["times"][-1]*24)


def test_changing_meter(rig):
    sc=make_score(122,24,meter=3)
    sc["times"]=[i*.5 if i<=12 else 6.+(i-12)*.4 for i in range(25)]
    p=plan_choreography(sc,{"sections":{"verse":{"phrase_beats":6,"motifs":["quiet","pulse"]}}})
    assert [v["start"] for v in p["phrases"]]==[0,6,12,18]
    beat=generate_motion(p,rig,fps=30)["beat"]
    np.testing.assert_allclose(beat[[0,180,192]],[0.,12.,13.])


def test_validate_inputs(score,rig):
    p=plan_choreography(score)
    invalid=deepcopy(p)
    invalid["hands"][1]["beat"]=0.
    with pytest.raises(ValueError):
        validate_plan(invalid)
    m=generate_motion(p,rig)
    m['rotations']['Head'][1]=0
    with pytest.raises(ValueError):
        validate_motion(m)
    raw=mannequin()
    raw["bones"]["Head"]["parent"]="Head"
    with pytest.raises(ValueError):
        map_rig(raw)


def test_unmapped_constraints():
    raw=mannequin()
    raw["bones"]["LeftFoot"]["constraints"].append(dict(type='COPY_TRANSFORMS',mute=False,influence=1.))
    r=map_rig(raw)
    assert not r['ready']
    assert any(i['code']=='controllers' for i in r["issues"])
    with pytest.raises(ValueError):
        Skeleton(r)
