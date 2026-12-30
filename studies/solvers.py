"""比較処理は二関節の脚で等しい足首目標を解き、到達誤差と所要時間を測ります。"""

import json
import time

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True),1e-10)


def solve_analytic(hips, targets, lengths):
    a,b=lengths
    delta=targets-hips
    dist=np.clip(np.linalg.norm(delta,axis=1,keepdims=True),abs(a-b)+1e-6,a+b-1e-6)
    tangent=unit(delta)
    pole=np.array([0.,-1.,0.])
    bend=unit(pole-np.sum(pole*tangent,axis=1,keepdims=True)*tangent)
    x=(a*a-b*b+dist*dist)/(2*dist)
    knees=hips+x*tangent+np.sqrt(np.maximum(0,a*a-x*x))*bend
    return knees,knees+b*unit(hips+dist*tangent-knees)


def solve_iterated(hips,targets,lengths,loops):
    a,b=lengths
    knees=hips+np.array([0.,-.09,-.38])
    for _ in range(loops):
        knees=targets+b*unit(knees-targets)
        knees=hips+a*unit(knees-hips)
    return knees,knees+b*unit(targets-knees)


def compare():
    result=[]
    t=np.arange(1800)/60
    hips=np.column_stack([.107+.089*np.sin(2*np.pi*t),.025*np.cos(2*np.pi*t),.875+.041*np.cos(4*np.pi*t)])
    target=np.broadcast_to([.1,.011,.109],hips.shape)
    legs=(.352,.477)
    main,raw=solve_analytic(hips,target,legs)
    for mode,fn in [('closed',lambda:solve_analytic(hips,target,legs))]+[(str(n),lambda n=n:solve_iterated(hips,target,legs,n)) for n in (2,8,32,128)]:
        fn()
        tick=time.perf_counter()
        for _ in range(12):
            knees,foot=fn()
        ms=(time.perf_counter()-tick)*1000/12
        err=1000*np.linalg.norm(foot-target,axis=-1)
        result.append(dict(method=mode,samples=len(t),ms=round(ms,3),p95_mm=round(float(np.quantile(err,.95)),5),
                           max_mm=round(float(err.max()),6),knee_diff_mm=round(1000*float(np.linalg.norm(knees-main,axis=-1).max()),4)))
    newlegs=(.432,.37)
    copied=hips+unit(main-hips)*newlegs[0]+unit(raw-main)*newlegs[1]
    hips2=hips.copy()
    hips2[:,2]-=sum(legs)-sum(newlegs)
    shifted=hips2+copied-hips
    new,foot=solve_analytic(hips2,target,newlegs)
    for mode,out in [('rotations',copied),('rotations_with_height',shifted),('target_with_height',foot)]:
        result.append(dict(method=mode,max_mm=round(1000*float(np.linalg.norm(out-target,axis=-1).max()),5),
                           lateral_span_mm=round(1000*float(np.ptp(out[:,0])),4)))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    compare()
