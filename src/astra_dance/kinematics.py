"""運動学の処理は二節の長さを維持し、局所軸で制限を確認してから末端の位置を再計算します。"""

from __future__ import annotations

import warnings
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from .tracks import lowpass, smooth


def norm(a):
    return np.linalg.norm(a,axis=-1)


def unit(a):
    return a/np.maximum(norm(a)[...,None],1.e-10)


def dot(a,b):
    return np.sum(a*b,axis=-1)


def mv(rot,v):
    return (rot@np.asarray(v)[...,None])[...,0]


def T(m):
    return np.swapaxes(m,-1,-2)


def matrix(x=0.,y=0.,z=0.,order="xyz"):
    a=np.stack(np.broadcast_arrays(x,y,z),axis=-1)
    return Rotation.from_euler(order,a).as_matrix()


def rotation_vector(v):
    return Rotation.from_rotvec(v).as_matrix()


def to_quat(m):
    q=Rotation.from_matrix(m).as_quat()
    if q.ndim==2:
        flip=np.where(dot(q[:-1],q[1:])<0,-1.,1.)
        q[1:]*=np.cumprod(flip)[:,None]
    return np.roll(q,1,axis=-1)


def from_quat(q):
    return Rotation.from_quat(np.roll(q,-1,axis=-1)).as_matrix()


def project(a,axis):
    return a-axis*dot(a,axis)[...,None]


def aim(a,b):
    u,v=unit(a),unit(b)
    cross=np.cross(u,v)
    length=norm(cross)
    co=np.clip(dot(u,v),-1,1)
    axis=unit(cross)
    rare=(length<1e-8)&(co<0)
    if np.any(rare):
        seed=np.eye(3)[np.argmin(np.abs(u),axis=-1)]
        axis=np.where(rare[...,None],unit(np.cross(u,seed)),axis)
    return rotation_vector(axis*np.arctan2(length,co)[...,None])


def frame(d,normal):
    x=unit(d)
    z=unit(project(normal,x))
    return np.stack([x,np.cross(z,x),z],axis=-1)


def two_link(root,target,pole,lengths,margin=.002):
    a,b=lengths
    ray=target-root
    length=np.clip(norm(ray),abs(a-b)+.012*(a+b),(a+b)*(1-margin))
    axis=unit(ray)
    bad=norm(axis)<.9
    axis[bad]=[0.,0.,-1.]
    vec=project(pole,axis)
    fallback=np.eye(3)[np.argmin(np.abs(axis),axis=1)]
    bend=unit(np.where((norm(vec)<1e-6)[:,None],project(fallback,axis),vec))
    x=(a*a-b*b+length**2)/(2*length)
    y=np.sqrt(np.maximum(0,a*a-x*x))
    return root+x[:,None]*axis+y[:,None]*bend,root+axis*length[:,None]


def limits(bone):
    for c in bone.get("constraints",[]):
        if c["type"]=="LIMIT_ROTATION" and c["space"]=="LOCAL" and not c["mute"] and c["influence"]>.999:
            order=c["order"].lower()
            if order not in ("xyz","xzy","zxy","zyx","yzx","yxz"):
                order="xyz"
            bounds=np.deg2rad([c["degrees"].get(k,[-180.,180.]) for k in order])
            return order,bounds[:,0],bounds[:,1]
    return None


def euler(rot,order):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Gimbal lock.*")
        return Rotation.from_matrix(rot).as_euler(order)


def clamp_rotation(rot,info):
    if not info:
        return rot
    order,lo,hi=info
    angles=euler(rot,order)
    return Rotation.from_euler(order,np.clip(angles,lo+1e-6,hi-1e-6)).as_matrix()


def smooth_rotation(r,fps,seconds=.045):
    q=to_quat(r)
    return from_quat(unit(lowpass(q,seconds,fps)))


class Body:
    def __init__(self,sk,root,fps):
        self.sk=sk
        self.root=root
        self.fps=fps
        self.n=len(root)
        self.identity=np.broadcast_to(np.eye(3),(self.n,3,3))
        self.pos={}
        self.delta={}
        self.local={}
        self.limited={}

    def parent(self,name):
        return self.sk.bones[name]['parent']

    def inherited(self,name):
        p=self.parent(name)
        if p and name!=self.sk.roles["pelvis"]:
            self.ensure(p)
            return self.delta[p]
        return self.identity

    def location(self,name):
        if name==self.sk.roles["pelvis"]:
            return self.root
        p=self.parent(name)
        if not p:
            return np.tile(self.sk.head[name],(self.n,1))
        self.ensure(p)
        return self.pos[p]+mv(self.delta[p],self.sk.head[name]-self.sk.head[p])

    def ensure(self,name):
        if name not in self.pos:
            self.set(name)

    def set(self,name,world=None,local=None):
        inherit=self.inherited(name)
        basis=self.sk.axes[name]
        self.pos[name]=self.location(name)
        if local is None and world is None:
            self.delta[name]=inherit
            return
        if local is None:
            local=basis.T@T(inherit)@world@basis
        local=np.broadcast_to(local,self.identity.shape)
        info=limits(self.sk.bones[name])
        if info is not None:
            applied=clamp_rotation(local,info)
            gap=Rotation.from_matrix(T(local)@applied).magnitude()
            if np.max(gap)>1e-4:
                self.limited[name]=np.maximum(self.limited.get(name,0.),np.rad2deg(gap))
            local=applied
        self.local[name]=local
        self.delta[name]=inherit@basis@local@basis.T

    def complete(self):
        for name in self.sk.order:
            self.ensure(name)
        return self

    def points(self):
        return {role:self.pos[name] for role,name in self.sk.roles.items()}

    def rotations(self):
        return {name:to_quat(local) for name,local in self.local.items()}


def reconstruct(sk,positions,rotations,fps):
    body=Body(sk,np.asarray(positions,dtype=float),fps)
    for name in sk.order:
        if name in rotations:
            body.set(name,local=from_quat(rotations[name]))
        else:
            body.set(name)
    return body


def bilateral_limits(sk,a,b):
    return limits(sk.bones[a]),limits(sk.bones[b])


def _bounded_arm(basis_a,basis_b,a0,b0,rest_a,rest_b,limits_a,limits_b,goal_a,goal_b,fps):
    """補正処理は制約のある肩と肘で、手首と肘の両方の位置誤差を減らします。"""
    oa,al,ah=limits_a
    ob,bl,bh=limits_b
    lo=np.concatenate([al,bl])+1e-4
    hi=np.concatenate([ah,bh])-1e-4
    scale=norm(a0)+norm(b0)
    a0=a0/scale
    b0=b0/scale
    goal_a=goal_a/scale
    goal_b=goal_b/scale
    initial=np.concatenate([euler(rest_a,oa),euler(rest_b,ob)],axis=1)
    x=np.clip(initial,lo,hi)
    # 姿勢の初期値には、等価な回転を表す角度の飛びが残ることがあります。
    prior=lowpass(x,.073,fps)
    x=.6*prior+.4*x
    target=np.concatenate([goal_b,.39*goal_a],axis=1)
    def estimate(v):
        ra=basis_a@Rotation.from_euler(oa,v[:,:3]).as_matrix()@basis_a.T
        rb=basis_b@Rotation.from_euler(ob,v[:,3:]).as_matrix()@basis_b.T
        elbow=mv(ra,a0)
        wrist=elbow+mv(ra@rb,b0)
        return np.concatenate([wrist,.39*elbow],axis=1)
    eye=np.eye(6)
    for i in range(10):
        pred=estimate(x)
        jac=np.stack([(estimate(x+1.e-4*row)-pred)*1.e4 for row in eye],axis=-1)
        rhs=mv(T(jac),target-pred)+.0035*(prior-x)
        solve=T(jac)@jac+.020*eye
        step=np.linalg.solve(solve,rhs[...,None])[...,0]
        x=np.clip(x+np.clip(step,-.36,.36),lo,hi)
        if i in (2,5,8):
            x=lowpass(x,.028,fps)
    x=lowpass(x,.037,fps)
    return Rotation.from_euler(oa,x[:,:3]).as_matrix(),Rotation.from_euler(ob,x[:,3:]).as_matrix()


def arm_orientation(upper,b0,forearm,fps,method):
    smoothed=smooth_rotation(upper,fps,.035)
    natural=aim(mv(smoothed,b0),forearm)@smoothed
    if method=="shoulder":
        return smoothed,natural
    raw=aim(mv(upper,b0),forearm)@upper
    delayed=smooth_rotation(raw,fps,.035)
    if method=="paired":
        return smoothed,delayed
    # 処理は素早く腕を引く前後だけ、上腕と前腕の回転を同じ時間幅でならします。
    vel=np.r_[0.,np.rad2deg(Rotation.from_matrix(T(raw[:-1])@raw[1:]).magnitude())*fps]
    fast=maximum_filter1d(vel,size=2*round(fps*.083)+1,mode="nearest")
    w=lowpass(smooth((fast-390.)/260.),.048,fps)
    diff=Rotation.from_matrix(T(natural)@delayed).as_rotvec()
    return smoothed,natural@rotation_vector(diff*w[:,None])


def arm_pole(chest,values,sign):
    """処理は、肩から手首へ向かう軸に対して肘を曲げる方向を返します。"""
    outward,front,high,spread=values[:,:4].T
    bias=np.column_stack([sign*(.19+1.21*spread-.44*np.maximum(0,outward)),
                          .48-.94*np.maximum(high,0)-.37*front,
                          -.86+.38*spread+.11*np.minimum(0,high)])
    return mv(chest,bias)


def arms(body,upper,side,sign,target,*,bounded=True,arm_filter="adaptive"):
    sk=body.sk
    a,b,c=[sk.roles[side+'_'+k] for k in ('upper_arm','forearm','hand')]
    start=body.location(a)
    chest=body.inherited(a)
    values=upper['hands'][side]
    twist,flex,curl=values[:,4:].T
    lengths=sk.arms[side]
    # 肘の候補は手首と肩を結ぶ線に対して外側かつ下方に置きます。
    pole=arm_pole(chest,values,sign)
    # 処理は肩と手首を結ぶ軸の周りで、肘が曲がる方向だけを変えます。左右の正負は鏡映に合わせます。
    swivel=upper.get("swivel",{}).get(side)
    if swivel is not None and np.any(swivel):
        pole=mv(rotation_vector(unit(target-start)*(sign*swivel)[:,None]),pole)
    elbow,wrist=two_link(start,target,pole,lengths,.011)
    a0=sk.head[b]-sk.head[a]
    b0=sk.head[c]-sk.head[b]
    aa=elbow-start
    bb=wrist-elbow
    ba,be=sk.axes[a],sk.axes[b]
    limA,limB=bilateral_limits(sk,a,b)
    axis=np.cross(a0,np.array([0.,-1.,0.]))
    if limB:
        order,ll,hh=limB
        dominant=np.argmax(hh-ll)
        candidate=be[:,"xyz".index(order[dominant])]*np.sign(ll[dominant]+hh[dominant])
        if abs(dot(unit(a0),candidate))<.55:
            axis=candidate
    if norm(axis)<1e-5:
        axis=np.cross(a0,np.array([0.,0.,1.]))
    goal_normal=np.cross(unit(aa),unit(bb))
    upper_rot=frame(aa,goal_normal)@frame(a0,axis).T
    upper_rot,fore_rot=arm_orientation(upper_rot,b0,bb,body.fps,"shoulder" if limA or limB else arm_filter)
    if limA and limB and bounded:
        local_a=ba.T@T(chest)@upper_rot@ba
        local_b=be.T@T(upper_rot)@fore_rot@be
        aa2,bb2=_bounded_arm(ba,be,a0,b0,local_a,local_b,limA,limB,
                            mv(T(chest),aa),mv(T(chest),wrist-start),body.fps)
        body.set(a,local=aa2)
        body.set(b,local=bb2)
    else:
        body.set(a,world=upper_rot)
        body.set(b,world=fore_rot)
    from .rig import between
    twist_chain=between(sk.bones,b,c)
    if twist_chain:
        last=b
        for bone in twist_chain:
            axis_twist=unit(sk.head[c]-sk.head[last])
            angle=np.deg2rad(sign*twist/len(twist_chain))
            body.set(bone,world=body.delta[last]@rotation_vector(axis_twist[None,:]*angle[:,None]))
            last=bone
    else:
        axis_twist=unit(sk.head[c]-sk.head[b])
        body.set(b,world=body.delta[b]@rotation_vector(axis_twist[None,:]*np.deg2rad(sign*twist)[:,None]))
    tip=body.location(c)
    wrist_delta=np.deg2rad(np.column_stack([flex,0.*flex,sign*(3.2+3*upper["breath"])]))
    body.set(c,local=Rotation.from_euler("xyz",wrist_delta).as_matrix())
    return target,tip,curl
