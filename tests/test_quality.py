from copy import deepcopy

import numpy as np
import pytest

from astra_dance.motion import refresh,retarget,generate_motion
from astra_dance.io import fingerprint
from astra_dance.quality import evaluate, compare,diagnose
from astra_dance.refine import refine
from astra_dance.plan import plan_choreography


@pytest.fixture()
def take(rig,score):
    return generate_motion(plan_choreography(score,style="idol"),rig)


def test_detect_and_repair_drift(take):
    before=deepcopy(take)
    take["root"][43:54,0]+=.039
    r=evaluate(take)
    assert r["summary"]["errors"]>0
    assert "cache" in r["summary"]["counts"]
    slipped=refresh(take)
    prior=evaluate(slipped)
    assert "slide" in prior["summary"]["counts"]
    out=refine(slipped,fix='feet',frames=(36,64),fade=5)
    fix=evaluate(out)
    assert not fix['summary']["errors"]
    assert np.allclose(out["root"],before["root"])
    assert not np.array_equal(slipped["root"],out["root"])
    assert compare(prior,fix)["same_plan"]
    assert len(diagnose(prior,code='slide',limit=1)['items'])==1
    assert diagnose(prior,code='slide',frames=(1,2))['total']==0


def test_vertical_error(take):
    take["root"][51:70,2]-=.015
    take["root"][78:82,2]+=.034
    chk=evaluate(take)
    assert {"float","underground"}.issubset(chk["summary"]["counts"])
    out=refine(take,report=chk)
    assert evaluate(out)["summary"]["errors"]==0


def test_change_only_range(take,rig):
    copy=fingerprint(take)
    out=refine(take,fix="angle",joint="head",degrees=[8.,3.,0.],frames=(41,67))
    assert fingerprint(take)==copy
    for k in ("rotations","targets","positions"):
        for name,x in take[k].items():
            assert np.array_equal(x[:40],out[k][name][:40])
            assert np.array_equal(x[67:],out[k][name][67:])
    assert not np.array_equal(out['rotations']['Head'],take['rotations']['Head'])
    assert np.allclose(retarget(out,rig)["rotations"]["Head"],out["rotations"]["Head"])


def test_wrong_report(take):
    a=evaluate(take)
    b=refine(take,fix='angle',joint="head",degrees=[0,1,0],frames=(4,5))
    with pytest.raises(ValueError):
        refine(b,report=a)


def test_correct_selected_hand_intersection(take):
    hit=dict(pair=["r_hand","torso"],frames=[20,21,61],samples=take["frames"],status="tested",
             directions_cm=[[f,x,*([8]*8)] for f,x in ((20,1.),(21,1.8),(61,2.8))])
    mesh=dict(samples=take["frames"],config_id="hands",intersections=[hit])
    report=evaluate(take,audit=dict(mesh=mesh,model_id="body"))
    issues=diagnose(report,code="collision")["items"]
    assert [r["hand_path"]["offset_cm"] for r in issues]==[[0.,2.,0.],[0.,3.,0.]]
    params=dict(report=report,fix="hand-path",from_surface=True,fade=3)
    one=refine(take,problem=issues[0]["problem"],**params)
    assert one["changes"][-1]["windows"]==[[17,24]]
    assert np.array_equal(one["positions"]["l_hand"],take["positions"]["l_hand"])
    assert np.array_equal(one["positions"]["r_hand"][24:],take["positions"]["r_hand"][24:])
    both=refine(take,**params)
    assert both["changes"][-1]["offsets_cm"]==[[0.,2.,0.],[0.,3.,0.]]
    assert np.array_equal(one["positions"]["r_hand"][:24],both["positions"]["r_hand"][:24])
    clean=dict(mesh=dict(mesh,intersections=[dict(hit,frames=[],directions_cm=[])]),model_id="body")
    after=evaluate(both,audit=clean)
    assert compare(report,after)["intersections"]["pairs"][0]["delta"]==-3
    assert compare(report,evaluate(both))["intersections"]["status"]=="incomplete"
    with pytest.raises(ValueError):
        refine(one,problem=issues[0]["problem"],**params)


@pytest.mark.parametrize("mode",["angle","support","smooth","hands","face","clothes","refresh","feet"])
def test_ops(take,mode):
    out=refine(take,fix=mode,frames=(6,42),degrees=[0,5.,0],joint='head')
    assert out["changes"][0]["fix"]==mode
    assert not evaluate(out)['summary']['errors']


def test_invalid(take):
    with pytest.raises(ValueError):
        refine(take,frames=(5,4))
    with pytest.raises(ValueError):
        evaluate(take,thresholds={"strange":-1})


def test_annotate(take):
    audit=dict(samples=4,intersections=[dict(pair=["hand","hem"],frames=[31,32,34])])
    bad=evaluate(take,audit=audit,loop=True)
    assert bad["summary"]["counts"]["collision"]==2
    short=evaluate(take,audit=audit,thresholds={"collision":1})
    assert [q["frames"] for q in short["issues"] if q["code"]=="collision"]==[[31,32]]
    with pytest.raises(ValueError):
        evaluate(take,thresholds={"collision":True})
    assert bad["summary"]["counts"]["loop"]==1
    assert bad['timing']['landing']['n']>0
    assert bad["reference"]["panel"]["limb_contrast"]["zone"] in ("above","below","inside")
    out=refine(take,report=bad)
    assert "clothes" in [op["fix"] for op in out["changes"]]
    assert bad["metrics"]["mesh_tested_frames"]==4


def test_surface_direct_and_tracked_measurements(take):
    auto=dict(confidence="medium",max_horizontal_drift=.019,trace=[
        dict(frame=1,height=-.04,drift=.008,residual_p90=.011),
        dict(frame=3,height=0,drift=.008,residual_p90=0)])
    hand=dict(trace=[dict(frame=1,height=.02),dict(frame=2,height=-.012)])
    audit=dict(intersections=[],samples=3,soles={"l":hand},tracked_soles={"l":auto},config_id="one")
    report=evaluate(take,audit=audit)
    metrics=report["metrics"]
    mm=take['rig']['unit_scale']*1000
    assert metrics['l_sole_floor_mm']==pytest.approx(.012*mm)
    assert metrics['l_sole_gap_mm']==pytest.approx(.02*mm)
    assert metrics['l_sole_vertex_max_mm']==pytest.approx(.019*mm)
    assert metrics['l_sole_drift_mm']==pytest.approx(.008*mm)
    assert metrics['l_sole_shape_mm']==pytest.approx(.011*mm)
    assert all(row['frames'][0]==row['frames'][1] for row in report['issues'] if row['code'].startswith("sole_"))
    audit['config_id']="two"
    assert not compare(report,evaluate(take,audit=audit))["same_mesh_config"]


def test_uncertain_measurements(take):
    audit=dict(intersections=[],samples=2,tracked_soles={"r":{"confidence":"none","trace":[]}})
    r=evaluate(take,audit=audit)
    assert r["metrics"]["r_sole_drift_mm"] is None
    assert diagnose(r,code="sole_uncertain")["total"]==1


@pytest.mark.parametrize("sample",[dict(frame=-1,height=.1),dict(frame=0,height=0),dict(frame=2,height=None),dict(frame=2,height=np.inf)])
def test_surface_bad_inputs(take,sample):
    audit=dict(intersections=[],samples=1,soles={"l":dict(trace=[sample])})
    with pytest.raises(ValueError):
        evaluate(take,audit=audit)


def test_first_hold_starts_when_music_begins(rig):
    from astra_dance.music import make_score
    plan=plan_choreography(make_score(120,8,offset=.2))
    key=plan["hands"][0]
    key.update(beat=0,hold=.4,accent=True)
    report=evaluate(generate_motion(plan,rig,fps=60))["choreography"]
    assert report["phrases"][0]["frames"][0]==13
    assert report["holds"][0]["frames"]==[13,24]
    assert report["holds"][0]["held_s"]<=.2
