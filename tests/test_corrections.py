"""試験は生成中に直した角度と、保存した回転に残った制限超過を区別します。"""

from copy import deepcopy
import json

import numpy as np
import pytest

from astra_dance import corrections
from astra_dance.io import encode
from astra_dance.kinematics import to_quat,matrix
from astra_dance.motion import refresh,generate_motion,validate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.refine import refine
from test_schema import validator


@pytest.fixture
def sample(rig,score):
    r=deepcopy(rig)
    n=r["roles"]["head"]
    r["bones"][n]["constraints"].append(dict(type="LIMIT_ROTATION",space="LOCAL",order="XYZ",
        influence=1.,mute=False,degrees={"z":[-3.,3.]}))
    m=generate_motion(plan_choreography(score,{"body":[{"beat":0,"gaze":21},{"beat":7,"gaze":33}]}),r)
    return m,n


def test_limited_at_generation(sample):
    m,n=sample
    validator('motion').validate(json.loads(encode(m)))
    r=evaluate(m)
    limits=[q for q in r['issues'] if q['code']=='limited']
    assert limits and limits[0]['part']==n and limits[0]['level']=='review'
    assert not [q for q in r['issues'] if q['code']=='limit']
    assert refresh(m)['constraints']==m['constraints']
    assert refresh(m,preserve_history=False)['constraints']=={}


def test_limit_at_output(sample):
    m,n=sample
    m['rotations'][n][21:26]=to_quat(matrix(z=np.array([1.01]*5)))
    warnings=[q for q in evaluate(m)['issues'] if q['code']=='limit']
    assert len(warnings)==1 and warnings[0]['frames']==[22,26]
    assert warnings[0]['level']=='error'
    fixed=refine(m,fix="refresh",frames=(22,26))
    assert not [q for q in evaluate(fixed)['issues'] if q['code']=='limit']
    assert fixed["constraints"][n]["max_correction_deg"]>54.


def test_local_edit_keeps_unaffected_history(sample):
    m,n=sample
    fixed=refine(m,fix="angle",joint='head',degrees=[0,0,-1],fade=0,frames=(31,41))
    before=corrections.track(m["constraints"][n],m["frames"])
    after=corrections.track(fixed["constraints"][n],m["frames"])
    np.testing.assert_array_equal(before[:30],after[:30])
    np.testing.assert_array_equal(before[41:],after[41:])
    assert np.max(before[30:41])>5 and not np.any(after[30:41])


@pytest.mark.parametrize("record",[None,{"frame":1},{"frame":500,"max_correction_deg":.5},
    {"frame":5,"max_correction_deg":.5,"samples":[[1,.1],[1,.5]]},
    {"frame":2,"max_correction_deg":1,"samples":[[2,.1],[3,.5]]},
    {"frame":7,"max_correction_deg":float('inf')}])
def test_invalid_metadata(sample,record):
    m,n=sample
    m["constraints"][n]=record
    with pytest.raises(ValueError):
        validate_motion(m)
