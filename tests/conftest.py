"""試験ではレスト姿勢、名前、身長と手足の比率を変更できる骨格を使います。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from astra_dance.rig import map_rig
from astra_dance.music import make_score


def mannequin(*, named=True, a_pose=False, size=1., arm=1., leg=1., turn=0):
    bones={}
    axis=Rotation.from_euler("z",turn,degrees=True).as_matrix()
    dx=(leg-1)*.86
    def add(name,parent,pos):
        xyz=size*(axis@pos)
        key=name if named else f"J{len(bones):02}"
        roll=(len(bones)*.41)%3.1
        bones[key]=dict(head=xyz.tolist(),tail=(xyz+[0.,0.,.05*size]).tolist(),
                   parent=parent,deform=True,inherit_rotation=True,constraints=[],
                   axes=(axis@Rotation.from_euler("xyz",[roll*.4,roll*.1,roll]).as_matrix()).tolist())
        return key
    hip=add("Pelvis",None,[0,0,.98+dx])
    chest=add("Spine",hip,[0,0,1.16+dx])
    neck=add("Neck",chest,[0,0,1.47+dx])
    add("Head",neck,[0,-.013,1.56+dx])
    for s,sgn in (('Left',1),('Right',-1)):
        thigh=add(s+"Thigh",hip,[.093*sgn,0,.94+dx])
        shin=add(s+"Shin",thigh,[.099*sgn,-.025,.08+.43*leg])
        foot=add(s+"Foot",shin,[.103*sgn,0,.08])
        add(s+"Toe",foot,[.11*sgn,-.155,.033])
        collar=add(s+"Collar",chest,[.04*sgn,0,1.42+dx])
        x=sgn*.169
        z=1.41+dx
        upper=add(s+"UpperArm",collar,[x,0,z])
        h=.59 if a_pose else 1.
        v=.808 if a_pose else 0.
        fore=add(s+"Forearm",upper,[x+h*.309*arm*sgn,.01,z-v*.309*arm])
        add(s+"Hand",fore,[x+h*.574*arm*sgn,-.01,z-v*.574*arm])
    return dict(armature="Test",scale=[1.,1.,1.],meshes=1,unit_scale=1.,bones=bones,
                bounds=(np.array([[-.85,-.20,0],[.85,.17,1.75+dx]])*size).tolist())


@pytest.fixture()
def rig():
    return map_rig(mannequin())


@pytest.fixture()
def score():
    score=make_score(115,16)
    score['sections']=[dict(start=0,end=8,name="A",role="verse",energy=.45),
                       dict(start=8,end=16,name="B",role="chorus",energy=.88)]
    return score
