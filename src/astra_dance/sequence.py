"""計画器は名前を付けた一連の動きを展開し、腕、体幹、足の指示を拍ごとに分けます。"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy

from .phrasing import design
from .plan import GESTURES, STYLES, _number, gesture


# 左右の反転で符号が変わるのは、左右の移動、横への傾き、縦軸回りの向きです。
LATERAL = {"turn","lean","gaze","shift","roll","heading","bank","pelvis","rib_side"}
SIDES = {"l":"r","r":"l"}
SETTINGS = {"style","theme","lead","energy","footwork","groove","phase","bounce","stride","sharpness","yaw","travel","lean"}
SOURCES = {"hands","steps","body"}


def _items(seq, layer, length):
    rows=seq.get(layer,[])
    if not isinstance(rows, list):
        raise ValueError(f"担当者は各まとまりの {layer} を配列で指定してください。")
    prev=-1.
    for row in rows:
        if isinstance(row,list):
            row=deepcopy(row)
            if layer=="hands" and 3<=len(row)<=5:
                item={"beat":row[0],"l":row[1],"r":row[2]}
                if len(row)>3:
                    item["hold"]=row[3]
                if len(row)>4:
                    if not isinstance(row[4],dict):
                        raise ValueError("担当者は手の配列の第 5 要素に遅れや軌道の設定を指定してください。")
                    item={**row[4],**item}
            elif layer=="steps" and 4<=len(row)<=10:
                item=dict(zip(("beat","side","x","front","yaw","air","lift","swing","pitch","apex"),row))
            else:
                raise ValueError(f"担当者は {layer} の各行に拍と動作を含む指定を入力してください。")
        elif isinstance(row,dict):
            item=deepcopy(row)
        else:
            raise ValueError(f"担当者は {layer} の各行に拍と動作の情報を指定してください。")
        t=_number(item.get("beat"),0,length,layer+".beat")
        if t<=prev or (t==length if layer!="steps" else t==0):
            raise ValueError(f"担当者は {layer} の拍を重複しない昇順にしてください。手と体幹の動作は次の開始拍より前に、着地は開始拍より後に設定してください。")
        prev=t
        yield item


def _hand(item,palette,mirror):
    for side in "lr":
        value=item.get(side)
        if isinstance(value,str) and value in palette:
            item[side]=deepcopy(palette[value])
        gesture(item.get(side))
    if not mirror:
        return item
    result={}
    for key,value in item.items():
        if key in SIDES or key in ("l_arc","r_arc","l_delay","r_delay","l_line","r_line","l_fingers","r_fingers"):
            key=SIDES[key[0]]+key[1:]
        result[key]=value
    return result


def _options(data,fields,context):
    if not isinstance(data,dict):
        raise ValueError(f"担当者は {context} に項目名と値の組を指定してください。")
    unknown=data.keys()-fields
    if unknown:
        raise ValueError(f"{context} に未対応の項目 {sorted(unknown)} があります。担当者は入力名を確認してください。")


def _layer(library,entry,key,length):
    name=entry.get(key,entry["use"])
    if not isinstance(name,str) or name not in library:
        raise ValueError(f"担当者は {key} の参照先に定義済みの動作名を指定してください。")
    source=library[name]
    if not isinstance(source,dict) or source.get("beats",8)!=length:
        raise ValueError(f"担当者は {name} の長さを引用元の {length} 拍に合わせてください。")
    return _items(source,key,length)


def arrange(score,intent,style,variation):
    from .plan import validate_plan

    library=intent.get("sequences",{})
    sequence=intent["arrangement"]
    palette=intent.get("gestures",{})
    if not isinstance(library,dict) or not library or not isinstance(sequence,list) or not sequence:
        raise ValueError("担当者は sequences で動作を定義し、arrangement に使用順に並べてください。")
    if not isinstance(palette,dict) or palette.keys() & GESTURES.keys():
        raise ValueError("担当者は gestures で既存名と重ならない名前を用いて手の着点を定義してください。")
    for name,value in palette.items():
        if not isinstance(value,list) or not name:
            raise ValueError("担当者は gestures に手の動作名と 3 または 7 要素の配列を指定してください。")
        gesture(value)
    for name,seq in library.items():
        _options(seq,SETTINGS|SOURCES|{"beats","purpose","jumps","spins","heel_lifts","kneels"},f"sequences.{name}")
    phrases=[]
    hands=[]
    body=[]
    feet=[]
    jumps=[]
    spins=[]
    lifts=[]
    kneels=[]
    sections=score["sections"]
    starts=[s["start"] for s in sections]
    start=0
    counts={}
    for i,entry in enumerate(sequence):
        if isinstance(entry,str):
            entry={"use":entry}
        _options(entry,SETTINGS|SOURCES|{"use","mirror","offset","turns","label"},f"arrangement[{i}]")
        name=entry.get("use")
        if not isinstance(name,str) or name not in library or not name:
            raise ValueError(f"計画器は配列の {i} 番の動作を参照できません。担当者は use と sequences の名称を確認してください。")
        base=library[name]
        length=base.get("beats",8)
        if type(length)!=int or not 1<=length<=64:
            raise ValueError(f"担当者は {name} の beats に 1 から 64 の整数を指定してください。")
        end=start+length
        sec=sections[bisect_right(starts,start)-1]
        if end>sec["end"]:
            raise ValueError(f"区間 {sec['name']} は {sec['end']} 拍で終わります。担当者は {name} の終了拍 {end} が区間の境界をまたがないように調整してください。")
        mirror=entry.get("mirror",False)
        if type(mirror)!=bool:
            raise ValueError("担当者は mirror に true または false を指定してください。")
        mirror^=bool(variation%2)
        sign=-1 if mirror else 1
        offset=entry.get("offset",[0,0])
        if not isinstance(offset,list) or len(offset)!=2:
            raise ValueError("担当者は offset に舞台上の右方向と前方向の移動量を指定してください。")
        dx,df=(_number(v,-8.,8.,"offset") for v in offset)
        turns=entry.get("turns",0)
        if type(turns)!=int or abs(turns)>8:
            raise ValueError("担当者は turns に直前までの回転数を −8 から 8 の整数で指定してください。")
        rot=turns*360
        if variation%2:
            # 全体の反転では、担当者が各区間に指定した舞台上の横位置と累積回転方向も入れ替えます。
            dx,rot=-dx,-rot
        changes=intent.get("sections",{})
        params={**sec,**changes.get(sec["role"],{}),**changes.get(sec["name"],{}),**base,**entry}
        kind=params.get("style",style)
        if not isinstance(kind,str) or kind not in STYLES:
            raise ValueError(f"担当者は {name} の style に {list(STYLES)} から選択してください。")
        *_,groove,phase,sharpness=STYLES[kind]
        leading=params.get("lead","l")
        if leading not in ("l","r"):
            raise ValueError("担当者は lead に l または r を指定してください。")
        yaw=_number(params.get("yaw",0.),-75.,75.,"yaw")
        p=dict(start=start,end=end,name=sec["name"],role=sec["role"],style=kind,energy=params["energy"],
               theme=params.get("theme",name),motif=entry.get("hands",name),repeat=counts.get(name,0),
               groove=params.get("groove",groove),lead=SIDES[leading] if mirror else leading,
               footwork=params.get("footwork",intent.get("footwork","sway")),phase=params.get("phase",phase),
               sharpness=params.get("sharpness",sharpness),bounce=params.get("bounce",1.),
               stride=params.get("stride",1.),yaw=sign*yaw,sequence=name,mirror=mirror)
        for k in ("travel","lean"):
            if k in params:
                pair=params[k]
                if not isinstance(pair,list) or len(pair)!=2:
                    raise ValueError(f"担当者は {k} に横方向と前後方向の値を指定してください。")
                p[k]=[sign*_number(pair[0],-30.,30.,k),pair[1]]
        if "label" in entry or "purpose" in base:
            p["purpose"]=entry.get("label",base.get("purpose"))
            if not isinstance(p["purpose"],str):
                raise ValueError(f"担当者は {name} の動作目的を文章で指定してください。")
        counts[name]=p["repeat"]+1
        phrases.append(p)
        prior=len(hands)
        for key in _layer(library,entry,"hands",length):
            key=_hand(key,palette,mirror)
            key["beat"]=round(start+key["beat"],6)
            key.setdefault("motif",p["motif"])
            hands.append(key)
        if len(hands)==prior:
            raise ValueError(f"担当者は {name} で手の着点を一つ以上指定してください。")
        points=list(_layer(library,entry,"body",length))
        if not points and intent.get("phrasing","full")=="full":
            _number(p["energy"],0.,1.,"energy")
            body.extend(design([p]))
        for point in points:
            if mirror:
                point={SIDES[k[0]]+k[1:] if k.startswith(("l_","r_")) else k:v for k,v in point.items()}
            for key in point.keys() & LATERAL:
                point[key]=sign*_number(point[key],-2880.,2880.,key)
            if "heading" in point:
                point["heading"]+=rot
            point["beat"]=round(start+point["beat"],6)
            body.append(point)
        for step in _layer(library,entry,"steps",length):
            if step.get("side") not in ("l","r"):
                raise ValueError(f"担当者は {name} の着地に左右どちらの足か指定してください。")
            step["beat"]=round(start+step["beat"],6)
            if mirror:
                step["side"]=SIDES[step["side"]]
            step["x"]=sign*_number(step.get("x"),-8.,8.,"x")+dx
            step["front"]=_number(step.get("front"),-8.,8.,"front")+df
            step["yaw"]=sign*_number(step.get("yaw",0.),-2880.,2880.,"yaw")+rot
            if "swing" in step:
                if not isinstance(step["swing"],list) or len(step["swing"])!=2:
                    raise ValueError("担当者は swing に画面右と前方の移動量を指定してください。")
                step["swing"][0]=sign*_number(step["swing"][0],-.85,.85,"swing")
            feet.append(step)
        for jump in _items(library[entry.get("steps",name)],"jumps",length):
            jump["beat"]=round(start+jump["beat"],6)
            if mirror and jump.get("trail") in ("l","r"):
                jump["trail"]=SIDES[jump["trail"]]
            if mirror and "travel" in jump:
                dx_jump=jump["travel"]
                if not isinstance(dx_jump,list) or len(dx_jump)!=2:
                    raise ValueError("担当者は跳躍の travel に横と前の移動量を配列で指定してください。")
                dx_jump[0]=-_number(dx_jump[0],-.74,.74,"jump.travel")
            landing=jump.get("landing")
            if isinstance(landing,dict):
                if "stagger" in landing:
                    landing["stagger"]=sign*_number(landing["stagger"],-.65,.65,"landing.stagger")
                if "facing" in landing or rot:
                    landing["facing"]=sign*_number(landing.get("facing",0.),-2880.,2880.,"landing.facing")+rot
            jumps.append(jump)
        for spin in _items(library[entry.get("steps",name)],"spins",length):
            spin["beat"]=round(start+spin["beat"],6)
            if mirror and spin.get("side") in ("l","r"):
                spin["side"]=SIDES[spin["side"]]
                spin["direction"]=-_number(spin.get("direction",1),-1,1,"direction")
            spins.append(spin)
        for key,track in (("heel_lifts",lifts),("kneels",kneels)):
            for event in _items(library[entry.get("steps",name)],key,length):
                event["beat"]=round(start+event["beat"],6)
                if mirror and event.get("side") in ("l","r"):
                    event["side"]=SIDES[event["side"]]
                track.append(event)
        start=end
    if start!=len(score["times"])-1:
        raise ValueError(f"配列の長さは {start} 拍です。担当者は計画を曲の終端 {len(score['times'])-1} 拍まで指定してください。")
    for cue in intent.get("cues",[]):
        t=_number(cue.get("beat"),0,start,"cue.beat")
        at=min(hands,key=lambda h:abs(h["beat"]-t))
        if abs(at["beat"]-t)>.00001:
            raise ValueError(f"担当者は {t} 拍の cue に対応する着点を sequences に加えるか、既存の着点の拍を指定してください。")
        for k in ("l","r","hold","settle","gaze_settle","accent","label","flow","l_delay","r_delay","l_arc","r_arc",
                  "l_line","r_line","l_fingers","r_fingers","intensity"):
            if k in cue:
                at[k]=cue[k]
        at.update(_hand(at,palette,False))
    result=dict(schema="astra.plan/1",score=score,phrases=phrases,hands=hands,
                body=intent.get("body",body),footprints=intent.get("footprints",feet),
                stage_radius=intent.get("stage_radius",1.6),variation=variation,
                character=intent.get("character",""),concept=intent.get("concept",""),edits=intent.get("edits",[]))
    for k in ("expression","shots","stance"):
        if k in intent:
            result[k]=deepcopy(intent[k])
    if jumps or "jumps" in intent:
        result["jumps"]=intent.get("jumps",jumps)
    if spins or "spins" in intent:
        result["spins"]=intent.get("spins",spins)
    if lifts or "heel_lifts" in intent:
        result["heel_lifts"]=intent.get("heel_lifts",lifts)
    if kneels or "kneels" in intent:
        result["kneels"]=intent.get("kneels",kneels)
    if "stance" in result and variation%2:
        original=result["stance"]
        if not isinstance(original,dict) or set(original)!={"l","r"}:
            raise ValueError("担当者は stance に両足の初期位置を指定してください。")
        flipped={}
        for k,v in original.items():
            if not isinstance(v,list) or len(v)!=3:
                raise ValueError("担当者は stance に初期位置の二成分と向きを指定してください。")
            flipped[SIDES[k]]=[-_number(v[0],-8.,8.,"x"),v[1],-_number(v[2],-75.,75.,"yaw")]
        result["stance"]=flipped
    return validate_plan(result)
