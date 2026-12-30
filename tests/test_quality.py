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
    assert bad["summary"]["counts"]["loop"]==1
    assert bad['timing']['landing']['n']>0
    assert bad["reference"]["panel"]["limb_contrast"]["zone"] in ("above","below","inside")
    out=refine(take,report=bad)
    assert "clothes" in [op["fix"] for op in out["changes"]]
    assert bad["metrics"]["mesh_tested_frames"]==4
