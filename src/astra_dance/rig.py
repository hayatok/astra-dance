"""解析器は骨の位置、親子関係、名前から人型の関節を対応付けます。"""

from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np

from .bridge import run_blender
from .io import fingerprint

SIDES = (("l", 1), ("r", -1))
NEEDED = ["pelvis", "head"] + [f"{s}_{r}" for s, _ in SIDES for r in
                                ("thigh", "shin", "foot", "upper_arm", "forearm", "hand")]
ALIASES = {
    "pelvis": ("hips", "pelvis", "hip", "腰","下半身"),
    "head": ("head","head01","頭"),
    "neck": ("neck","neck01","首"),
    "collar": ("clavicle","collar","shoulderbase","肩"),
    "upper_arm": ("upperarm","arm","uparm","腕"),
    "forearm": ("forearm","lowerarm","elbow","ひじ","肘"),
    "hand": ("hand","wrist","手首"),
    "thigh": ("thigh","upleg","upperleg","hip","femur","足"),
    "shin": ("shin","leg","lowerleg","calf","knee","ひざ","膝"),
    "foot": ("foot","ankle","足首"),
    "toe": ("toebase","toes","toe","ball","つま先")
}


def normalized_name(name):
    token=name.rsplit(":",1)[-1]
    token=re.sub(r"^(?:mixamorig\d*|def[-_.]|bip0*1[ _])","",token,flags=re.I)
    parts=[x for x in re.split(r"[-_. ]+",token.lower()) if x]
    side=""
    if not parts:
        return "",""
    for n,code in (("left","l"),("right","r"),("左","l"),("右","r")):
        if parts[0].startswith(n):
            side=code
            parts[0]=parts[0][len(n):]
            break
        if parts[-1].endswith(n):
            side=code
            parts[-1]=parts[-1][:-len(n)]
            break
    if len(parts)>1 and parts[-1] in ("l","r"):
        side=parts.pop()
    if len(parts)>1 and parts[0] in ("l","r"):
        side=parts.pop(0)
    return side,"".join(parts)


def branch(bones, bone):
    seen=set()
    out=[]
    while bone:
        if bone in seen or bone not in bones:
            raise ValueError("解析器は不正な骨の親子関係を検出しました。担当者は対応表を作り直してください。")
        seen.add(bone)
        out.append(bone)
        bone=bones[bone]["parent"]
    return out[::-1]


def between(bones, a, b):
    path=branch(bones,b)
    if a not in path:
        return []
    return path[path.index(a)+1:-1]


def _geometric(bones,lo,hi,roles,front):
    H=hi[2]-lo[2]
    pos={n:np.array(v["head"]) for n,v in bones.items()}
    def z(n):
        return (pos[n][2]-lo[2])/H
    paths={k:branch(bones,k) for k in bones}
    def primary(n):
        return not re.search(r"^(?:ctrl|drv|fk|ik|mch|org|pole)[._-]",n,re.I)
    pool=[n for n in bones if primary(n) and bones[n]["deform"]] or list(bones)
    pelvis=roles.get("pelvis")
    if not pelvis:
        forks=[]
        for n in pool:
            if .34<z(n)<.74:
                low={p[p.index(n)+1] for x in pool if z(x)<.19 and n in (p:=paths[x])[:-1]}
                high=any(z(x)>.74 and n in paths[x] for x in pool)
                if len(low)>=2 and high:
                    forks.append((abs(z(n)-.54),n))
        if not forks:
            return
        pelvis=min(forks)[1]
        roles["pelvis"]=pelvis
    center=pos[pelvis]
    if front is not None:
        lateral=np.cross([0.,0.,1.],front)
    elif all(s+"_thigh" in roles for s,_ in SIDES):
        lateral=pos[roles["l_thigh"]]-pos[roles["r_thigh"]]
    else:
        low=[n for n in pool if .025<z(n)<.16 and pelvis in paths[n]]
        lateral=np.array([1.,0.,0.])
        if len(low)>=2:
            vecs=np.stack([pos[n]-center for n in low])
            vecs[:,2]=0.
            _,_,vt=np.linalg.svd(vecs,full_matrices=False)
            lateral=vt[0]
            if lateral[np.argmax(abs(lateral))]<0:
                lateral=-lateral
            toes=[pos[n]-pos[bones[n]["parent"]] for n in pool if z(n)<.09 and bones[n]["parent"] in low]
            if toes and np.dot(np.cross(lateral,[0,0,1]),np.mean(toes,axis=0))<0:
                lateral=-lateral
    lateral=np.asarray(lateral,dtype=float)
    lateral[2]=0.
    lateral/=max(1e-8,np.linalg.norm(lateral))
    def x(n):
        return (pos[n]-center)@lateral/H
    central=[n for n in pool if abs(x(n))<.06 and pelvis in paths[n] and z(n)>.73]
    if central:
        roles.setdefault("head",min(central,key=lambda n:abs(z(n)-.842)+
                         1.5*abs(x(n))+.28*np.linalg.norm((pos[n]-center)[:2])/H))
    for s,sign in SIDES:
        suffix=s+"_"
        group=[n for n in pool if pelvis in paths[n] and x(n)*sign>.012]
        legs=[]
        arms=[]
        for n in group:
            path=[k for k in paths[n] if k in group]
            if .015<z(n)<.17 and len(path)>=3:
                for i,u in enumerate(path[:-2]):
                    for v in path[i+1:-1]:
                        if not (.34<z(u)<.69 and .14<z(v)<.44 and z(u)>z(v)>z(n)):
                            continue
                        cost=abs(z(u)-z(pelvis))+.7*abs(z(v)-.29)+abs(z(n)-.07)+abs(x(u))*.5
                        legs.append((cost,u,v,n))
            if .35<z(n)<.97 and len(path)>=3:
                for i,u in enumerate(path[:-2]):
                    if not (.64<z(u)<.94 and .047<sign*x(u)<.19):
                        continue
                    for v in path[i+1:-1]:
                        a,b=[np.linalg.norm(pos[r]-pos[t])/H for r,t in ((u,v),(v,n))]
                        if min(a,b)<.066 or max(a,b)>.285:
                            continue
                        cost=(abs(z(u)-.79)+abs(x(u)*sign-.1)+abs(a-.17)+abs(b-.146)
                              +.03*abs(len(path)-i-3))
                        arms.append((cost,u,v,n))
        for chain,keys in [(legs,("thigh","shin","foot")),(arms,("upper_arm","forearm","hand"))]:
            if chain:
                for key,name in zip(keys,min(chain)[1:]):
                    roles.setdefault(suffix+key,name)
        foot=roles.get(suffix+"foot")
        toes=[n for n in group if bones[n]["parent"]==foot and z(n)<.13]
        if foot and toes:
            roles.setdefault(suffix+"toe",min(toes,key=z))
    if all(k in roles for k in ("l_upper_arm","r_upper_arm","head")):
        arms=[paths[roles[s+"_upper_arm"]] for s,_ in SIDES]
        shared=[n for n in arms[0] if n in arms[1] and n in paths[roles["head"]]]
        if shared:
            fork=shared[-1]
            for s,_ in SIDES:
                part=between(bones,fork,roles[s+"_upper_arm"])
                if part:
                    roles.setdefault(s+"_collar",part[-1])
            neck=between(bones,fork,roles["head"])
            if neck:
                roles.setdefault("neck",neck[-1])


def _by_names(bones):
    roles={}
    named={n:normalized_name(n) for n in bones}
    for role,tokens in ALIASES.items():
        for s in ([""] if role in ("pelvis","head","neck") else ["l","r"]):
            choices=[]
            for name,(sd,token) in named.items():
                if s==sd and token in tokens:
                    choices.append((not bones[name]["deform"],tokens.index(token),name))
            if choices:
                roles[(s+"_" if s else "")+role]=min(choices)[2]
    for s,_ in SIDES:
        candidates=[n for n,(side,label) in named.items() if s==side and label=="shoulder"]
        if candidates:
            role=s+("_collar" if s+"_upper_arm" in roles else "_upper_arm")
            roles.setdefault(role,candidates[0])
    return roles


def signature(raw):
    return fingerprint({"armature":raw["armature"],"bones":[[n,b["parent"],np.round(b["head"],5).tolist(),
                        np.round(b["axes"],5).tolist()] for n,b in sorted(raw["bones"].items())]})


def map_rig(raw, override=None):
    over=override or {}
    if not isinstance(over,dict) or not isinstance(over.get("controls",{}),dict) or not isinstance(over.get("options",{}),dict):
        raise ValueError("担当者は対応表と controls、options に項目名と値の組を指定してください。")
    bones=raw["bones"]
    if not isinstance(bones,dict) or not bones:
        raise ValueError("解析器はボーンの記録を必要とします。担当者は inspect-rig を再実行してください。")
    roles=_by_names(bones)
    found=set(roles)
    manual=over.get("roles",{})
    if not isinstance(manual,dict):
        raise ValueError("対応表の roles には、担当者が役割と骨名の組を指定してください。")
    for key,name in manual.items():
        if name not in bones:
            raise ValueError(f"指定した {key} の骨 {name} は存在しません。担当者は bones のキーから選択してください。")
        roles[key]=name
    lo,hi=map(np.array,raw["bounds"])
    if hi[2]-lo[2]<1e-5:
        raise ValueError("解析器は高さを測定できません。担当者は上方向とメッシュの尺度を確認してください。")
    front=over.get("front")
    if front is not None and (np.shape(front)!=(3,) or not np.isfinite(front).all() or np.linalg.norm(front[:2])<1e-6):
        raise ValueError("担当者は front に水平成分がある三次元ベクトルを指定してください。")
    _geometric(bones,lo,hi,roles,front)
    missing=sorted(set(NEEDED)-roles.keys())
    issues=[]
    def issue(kind,msg,block=True):
        issues.append(dict(code=kind,level="error" if block else "review",message=msg))
    if missing:
        issue("missing",f"解析器は {', '.join(missing)} を判別できません。担当者は roles で骨名を指定してください。")
    if len(set(roles.values()))!=len(roles):
        issue("duplicate","対応表は同じ骨を複数の役割に割り当てています。担当者は各役割に異なる骨を指定してください。")
    if any(v<1e-8 for v in raw["scale"]) or np.ptp(raw["scale"])>max(raw["scale"])*.001:
        issue("scale","骨格が反転しているか各軸の倍率が異なります。担当者は作業用コピーで正の一様な倍率を設定してください。")
    if raw.get("meshes",0)==0:
        issue("no_mesh","解析器は関連するメッシュを検出できません。担当者は床の位置を floor で指定してください。",False)
    if not raw.get("has_pose",True):
        issue("rest_display","リグは基準姿勢を表示しています。処理は出力コピーで姿勢の表示を有効にします。",False)
    if not missing:
        for s,_ in SIDES:
            for chain in [("pelvis",s+"_thigh",s+"_shin",s+"_foot"),("pelvis",s+"_upper_arm",s+"_forearm",s+"_hand"),("pelvis","head")]:
                for a,b in zip(chain,chain[1:]):
                    if roles[a] not in branch(bones,roles[b])[:-1]:
                        issue("hierarchy",f"{roles[b]} は {roles[a]} の子孫ではありません。担当者は階層と roles を照合してください。")
                    elif a!="pelvis" and np.linalg.norm(np.subtract(bones[roles[a]]["head"],bones[roles[b]]["head"]))<1e-6:
                        issue("length",f"{roles[a]} と {roles[b]} の始点が一致します。担当者は曲がる部位の骨を選択してください。")
        if front is None:
            lat=np.subtract(bones[roles["l_thigh"]]["head"],bones[roles["r_thigh"]]["head"])
            front=np.cross(lat,[0.,0.,1.])
            if np.linalg.norm(front)<1e-7:
                issue("orientation","解析器は左右の向きを決められません。担当者は front に水平な向きを指定してください。")
                front=[0.,-1.,0.]
    if front is None:
        front=[0.,-1.,0.]
    front=np.asarray(front,dtype=float).copy()
    front[2]=0.
    front/=np.linalg.norm(front)
    sources={k:("manual" if k in manual else "name" if k in found else "hierarchy") for k in roles}
    if any(sources.get(k)=="hierarchy" for k in NEEDED):
        issue("inferred","解析器は一部の骨を位置と階層から推定しました。担当者は正面と左右、関節の位置を確認してください。",False)
    controls=over.get("controls",{})
    for role,name in controls.items():
        if name not in bones:
            raise ValueError(f"指定した制御用の骨 {name} がありません。担当者は controls を修正してください。")
    governed=[]
    ik=[]
    for name,b in bones.items():
        for c in b["constraints"]:
            if c["mute"] or c["influence"]<.001:
                continue
            if c["type"]=="IK":
                ik.append(dict(owner=name,**c))
            if name in roles.values() and c["type"] not in ("LIMIT_ROTATION","LIMIT_SCALE"):
                governed.append(name)
    if governed and not controls:
        issue("controllers",f"制約が {', '.join(sorted(set(governed))[:5])} などの姿勢を制御します。担当者は制御用の骨を controls に指定してください。")
    if controls:
        keys={"pelvis"}|{s+"_"+v for s,_ in SIDES for v in ("foot","hand","knee_pole","elbow_pole")}
        if keys-controls.keys():
            issue("controls",f"担当者は controls に {sorted(keys-controls.keys())} を追加してください。")
    if any(not bones[n]["inherit_rotation"] for n in roles.values()):
        issue("inherit","一部の骨が親の回転を継承しません。担当者は継承方法を確認してください。")
    floor=float(over.get("floor",lo[2]))
    if not np.isfinite(floor):
        raise ValueError("担当者は floor に有限の床の高さを指定してください。")
    if "pelvis" in roles:
        origin=np.array(bones[roles["pelvis"]]["head"],float)
        origin[2]=floor
    else:
        origin=np.array([0,0,floor])
    info=dict(schema="astra.rig/1",signature=signature(raw),height=round(float(hi[2]-floor),6),floor=floor,
              front=front.tolist(),origin=origin.tolist(),roles=roles,sources=sources,controls=controls,
              ik=ik,issues=issues,ready=not any(i["level"]=="error" for i in issues),
              options=over.get('options',{}))
    if controls and info["ready"]:
        from .controllers import _validate
        try:
            _validate({**raw,**info})
        except (ValueError,TypeError) as exc:
            issue("ik_map",str(exc))
            info["ready"]=False
    result={**raw,**info}
    result.pop("channel_info",None)
    if result["ready"]:
        result["channel_info"]=Skeleton(result).channel_info
        info=result["channel_info"]
        if "other_shape_input" in info["reasons"]:
            issue("other_shape_input",info["reasons"]["other_shape_input"],False)
    return result


def inspect_rig(model,*,mapping=None,armature=None,blender=None,log=None,calibrate_soles=False):
    selected=armature or (mapping or {}).get("armature")
    raw=run_blender("inspect",model,armature=selected,blender=blender,log=log)
    profile=map_rig(raw,mapping)
    if calibrate_soles and profile["ready"]:
        samples=run_blender("sample_soles",model,armature=profile["armature"],blender=blender,profile=profile)
        for row in samples.values():
            if row["status"]=="unsupported":
                profile["issues"].append(dict(code="sole_profile",level="review",message=row["message"]))
        profile["sole_profile"]=samples
    return profile


@dataclass
class Skeleton:
    rig: dict

    def __post_init__(self):
        r=self.rig
        if not r.get("ready") or r.get("signature")!=signature(r):
            reasons=" ".join(i["message"] for i in r.get("issues",[]) if i["level"]=="error")
            raise ValueError("ツールは対応表を使用できません。担当者は inspect-rig で表を作り直してください。"+reasons)
        self.roles=r["roles"]
        self.bones=r["bones"]
        self.up=np.array([0.,0.,1.])
        self.front=np.array(r["front"])
        self.world=np.stack([np.cross(self.up,self.front),-self.front,self.up],axis=1)
        self.origin=np.array(r["origin"])
        self.head={k:self.world.T@(np.asarray(v['head'])-self.origin) for k,v in self.bones.items()}
        self.axes={k:self.world.T@np.asarray(v["axes"]) for k,v in self.bones.items()}
        self.order=sorted(self.bones,key=lambda x:len(branch(self.bones,x)))
        self.legs={s:self.lengths(s,"thigh","shin","foot") for s,_ in SIDES}
        self.arms={s:self.lengths(s,"upper_arm","forearm","hand") for s,_ in SIDES}
        self.leg=float(np.mean([sum(v) for v in self.legs.values()]))
        self.pelvis=self.point("pelvis")
        self.height=r["height"]
        self.scale=float(np.mean(r["scale"]))
        self.spine=between(self.bones,self.roles['pelvis'],self.roles['head'])
        if self.leg<=0 or self.height<=0 or min(self.point(s+'_foot')[2] for s,_ in SIDES)<-self.leg*.01:
            raise ValueError("対応表の脚長または床の高さが不正です。担当者は roles と floor を確認してください。")
        # 処理は旧版のリグや編集後の対応表でも、同じ条件で担当を判定し直します。
        from .channels import inspect_channels, local_limits
        self.channel_info=inspect_channels(self)
        self.bones=local_limits(self)

    def point(self,role):
        return self.head[self.roles[role]]

    def lengths(self,side,*roles):
        return np.linalg.norm(np.diff([self.point(side+"_"+k) for k in roles],axis=0),axis=1)
