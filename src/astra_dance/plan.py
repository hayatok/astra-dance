"""計画器は曲の区間から手の着点と足運びの目的を別々に組み立てます。"""

from __future__ import annotations

import copy
import math
from bisect import bisect_right

from .music import validate_score
from .phrasing import BOUNDS,design

# 各行は肩から手首までの外向き、前向き、高さ、肘の開き、前腕のひねり、手の曲げ、指の握りを表します。
GESTURES = {
    "rest": [.18,.13,-.95,.18,0,6,.21],
    "drift": [.32,.22,-.83,.25,10,-9,.11],
    "back": [.23,-.18,-.87,.24,-5,10,.28],
    "low": [.64,.18,-.68,.23,-22,0,.1],
    "pocket": [-.01,.24,-.67,.83,9,10,.28],
    "waist": [-.09,.32,-.43,.82,22,17,.17],
    "center": [-.26,.41,-.26,.52,12,11,.23],
    "heart": [-.25,.36,-.075,.30,12,5,.14],
    "guard": [-.1,.52,.025,.14,-20,8,.69],
    "cross": [-.69,.46,-.16,.18,12,-4,.58],
    "scoop": [-.19,.6,-.48,.4,-32,-14,.13],
    "offer": [.04,.82,-.30,.13,-63,-8,.09],
    "punch": [-.055,.963,.03,.1,63,0,.83],
    "reach": [.58,.762,.03,.36,13,-4,.13],
    "open": [.937,.209,.13,.28,-18,-12,.09],
    "wing": [.94,.07,-.19,.24,30,4,.1],
    "high": [.596,.228,.727,.36,10,-13,.1],
    "star": [.774,.197,.514,.43,34,2,.11],
    "up": [.215,.24,.9,.48,8,-7,.11],
    "arc": [-.042,.33,.825,.7,6,-19,.13],
    "frame": [.2,.309,.397,.56,3,-9,.15],
    "ear": [.0,.35,.265,.74,10,8,.11],
    "cheek": [-.092,.391,.19,.38,-19,1,.23],
    "wave": [.43,.38,.405,.57,-5,-24,.06],
    "snap": [.315,.37,.184,.69,46,12,.13],
    "elbow": [.05,.404,-.22,1.,35,12,.43],
    "fold": [-.43,.36,-.355,.28,26,7,.47],
    "angle": [.512,.536,-.31,.83,44,25,.36],
    "signal": [.22,.655,.49,.33,-16,-5,.09],
}
# 各まとまりは主役の手と応答する手の相対的な着点を持ちます。計画器は反復時に向きと高さを調整します。
CELLS = {
    "listen": [(0,"rest","drift"),(1.5,"waist","rest"),(2.5,"heart","pocket"),(3.5,"center","rest")],
    "breathe": [(0,"low","drift"),(1.75,"offer","scoop"),(3,"center","drift")],
    "answer": [(0,"guard","waist"),(.85,"center","drift"),(2,"reach","heart"),(3.2,"waist","center")],
    "circle": [(0,"wing","center"),(1,"high","offer"),(2,"arc","low"),(3.35,"ear","pocket")],
    "shine": [(0,"high","heart"),(1.28,"frame","cheek"),(2,"cheek","cheek"),(3.2,"wave","pocket")],
    "echo": [(0,"heart","heart"),(.9,"wave","waist"),(2,"high","wing"),(3.2,"snap","center")],
    "focus": [(0,"star","waist"),(.82,"elbow","elbow"),(1.5,"cross","pocket"),(2.65,"punch","guard"),(3.35,"guard","center")],
    "slice": [(0,"open","guard"),(.9,"center","elbow"),(1.65,"waist","low"),(2.65,"cross","waist"),(3.3,"snap","elbow")],
    "pull": [(0,"punch","waist"),(.85,"elbow","scoop"),(1.65,"center","guard"),(2.6,"low","angle"),(3.25,"pocket","center")],
    "rock": [(0,"angle","drift"),(1.3,"scoop","back"),(2,"guard","angle"),(3.1,"center","low")],
    "line": [(0,"high","low"),(1.65,"open","wing"),(2.65,"reach","center"),(3.55,"scoop","heart")],
    "rise": [(0,"waist","center"),(1.35,"offer","offer"),(2.55,"signal","frame"),(3.45,"up","open")],
    "close": [(0,"wing","heart"),(1.25,"center","center"),(2.35,"heart","pocket")],
    "quiet": [(0,"pocket","drift"),(2.5,"waist","rest")],
    "pulse": [(0,"elbow","elbow"),(1.35,"waist","waist"),(2.4,"guard","center"),(3.2,"pocket","pocket")],
}

# 各行の順序は主題、応答、控えめな動き、発展、足運び、強調する方向、拍からのずれ、動きの鋭さを表します。
STYLES = {
    "pop": ("answer","circle","listen","line","step_touch","down",.012,.48),
    "idol": ("shine","echo","listen","circle","step_touch","up",-.035,.60),
    "kpop": ("focus","slice","answer","pull","open_close","down",.012,.81),
    "hiphop": ("pull","rock","rock","slice","groove","down",.062,.65),
    "jazz": ("line","circle","breathe","rise","diagonal","up",-.018,.48),
    "lyrical": ("breathe","line","listen","circle","sway","up",.04,.15),
}
STEPS=("still","sway","groove","march","step_touch","open_close","diagonal","travel","kick","pivot","tap","wide")
VECTORS=("rest","drift","pocket","waist","center","heart","frame","wave","star","high","up")
LIFT={"low":"wing","wing":"open","open":"star","star":"high","high":"up","drift":"low","offer":"reach","wave":"star","center":"heart","guard":"snap"}


def _number(val,lo,hi,field):
    if isinstance(val,bool) or not isinstance(val,(float,int)) or not math.isfinite(val) or not lo<=val<=hi:
        raise ValueError(f"項目 {field} が範囲外です。担当者は {lo} 以上 {hi} 以下の有限の数値を指定してください。")
    return val


GESTURE_LIMITS = ((-1, 1.2), (-.48, 1.15), (-1.1, 1.15), (0, 1), (-120, 120), (-70, 70), (0, 1))


def gesture(value):
    if isinstance(value,str) and value in GESTURES:
        return list(GESTURES[value])
    if not isinstance(value,list) or len(value) not in (3,7):
        raise ValueError(f"計画器は手の着点 {value} を解釈できません。担当者は動作名または 3、7 要素の配列を指定してください。")
    target=value+([.42,0,0,.16] if len(value)==3 else [])
    for v,(a,b) in zip(target,GESTURE_LIMITS):
        _number(v,a,b,"gesture")
    return target


def finger_curl(value):
    """計画器は親指から小指までの曲げの割合を返します。指の開き角は元の骨格に従います。"""
    shapes = {
        "point": [.55, .00, .89, .90, .86],
        "two": [.56, .01, .02, .91, .88],
        "open": [.06, .00, .00, .02, .04],
        "soft": [.21, .08, .14, .22, .30],
        "fist": [.82, .94, .91, .91, .88],
    }
    if isinstance(value, str) and value in shapes:
        return shapes[value]
    if not isinstance(value, list) or len(value) != 5:
        raise ValueError("担当者は指の形に point、two、open、soft、fist または親指から小指までの曲げの割合を 5 個指定してください。")
    return [_number(x, 0., 1., "fingers") for x in value]


def section_index(plan,beat):
    return max(0,bisect_right([p["start"] for p in plan["phrases"]],beat)-1)


def validate_plan(plan):
    from .camera import validate_shots
    from .expression import validate_expression
    from .jump import validate_jumps
    from .rock import rock_times, validate_heel_lifts
    from .spin import validate_spins
    if not isinstance(plan,dict) or plan.get("schema")!="astra.plan/1":
        raise ValueError("計画器が形式を識別できません。担当者は astra.plan/1 のデータを指定してください。")
    n=len(validate_score(plan.get("score"))["times"])-1
    if plan.get("swing","fixed") not in ("fixed","phrased"):
        raise ValueError("担当者は足の運び swing に fixed または phrased を指定してください。")
    composition=plan.get("composition",{})
    if not isinstance(composition,dict) or not isinstance(composition.get("swing_windows",[]),list):
        raise ValueError("担当者は composition の swing_windows に足の運びを変える区間を配列で指定してください。")
    for window in composition.get("swing_windows",[]):
        if not isinstance(window,list) or len(window)!=3 or window[2] not in ("fixed","phrased"):
            raise ValueError("担当者は swing_windows の各行に開始拍、終了拍、fixed か phrased の順で指定してください。")
        a=_number(window[0],0,n,"swing_windows.start")
        if _number(window[1],a,n,"swing_windows.end")==a:
            raise ValueError("担当者は足の運びを変更する区間の終端を開始拍より後に指定してください。")
    validate_expression(plan.get("expression",{}),n)
    validate_shots(plan.get("shots",[]),n)
    validate_jumps(plan,n)
    validate_spins(plan,n)
    phrases=plan.get("phrases")
    if not isinstance(phrases,list) or not phrases:
        raise ValueError("計画器にはフレーズが必要です。担当者は phrases を指定してください。")
    end=0
    for p in phrases:
        if not isinstance(p,dict) or type(p.get("start"))!=int or p["start"]!=end or type(p.get("end"))!=int or p["end"]<=end:
            raise ValueError(f"フレーズの範囲が連続していません。担当者は開始拍 {end} と、それより後の整数の終了拍を指定してください。")
        end=p["end"]
        if p.get("footwork") not in STEPS or p.get("groove") not in ("down","up"):
            raise ValueError(f"担当者は足運びを {STEPS} から選び、groove に down または up を指定してください。")
        if p.get('lead') not in ('l','r'):
            raise ValueError("担当者は lead に l または r を指定してください。")
        for name,lo,hi in [('energy',0,1),('yaw',-75,75),('stride',0,1.35),('bounce',0,1.8),
                            ('phase',-.35,.35),('sharpness',0,1)]:
            _number(p.get(name),lo,hi,name)
        for name in ("name","role","motif","style"):
            if not isinstance(p.get(name),str) or not p[name]:
                raise ValueError(f"担当者はフレーズの {name} に文字列を指定してください。")
        if not isinstance(p.get("theme",""),str):
            raise ValueError("担当者は theme に共通する主題の名称を指定してください。")
        for key in ("travel","lean"):
            if key in p:
                if not isinstance(p[key],list) or len(p[key])!=2:
                    raise ValueError(f"担当者は {key} に 2 要素の配列を指定してください。")
                for v in p[key]:
                    _number(v,-2 if key=="travel" else -30,2 if key=="travel" else 30,key)
    if end!=n:
        raise ValueError(f"計画の終端と曲の終端が異なります。担当者は最後のフレーズを {n} 拍まで設定してください。")
    prev=-1.
    if not isinstance(plan.get("hands"),list) or not plan["hands"]:
        raise ValueError("手の動作がありません。担当者は hands に着点を指定してください。")
    previous_side={"l":-1.,"r":-1.}
    for h in plan['hands']:
        if not isinstance(h,dict):
            raise ValueError("担当者は手の着点に拍と左右の動作を指定してください。")
        b=_number(h.get("beat"),0,n,"beat")
        if b<=prev:
            raise ValueError(f"手の着点が重複するか順序が逆です。担当者は {b} 拍の前後を確認してください。")
        prev=b
        _number(h.get("hold",0),0,n,"hold")
        _number(h.get("settle",0),0,1,"settle")
        _number(h.get("gaze_settle",0),0,1,"gaze_settle")
        _number(h.get("intensity",1),0,1.35,"intensity")
        _number(h.get("flow",0.),0.,1.,"flow")
        _number(h.get("attack",0.),-1.,1.,"attack")
        if h.get("hold_space","stage") not in ("stage","spin"):
            raise ValueError("担当者は手の保持を測る向きに stage または spin を指定してください。")
        for key in "lr":
            gesture(h.get(key))
            if key+"_hold" in h:
                _number(h[key+"_hold"],h.get("hold",0.),n,key+"_hold")
            if key+"_fingers" in h:
                finger_curl(h[key+"_fingers"])
            _number(h.get(key+"_line",0.),0.,1.,key+"_line")
            at=b+_number(h.get(key+"_delay",0.),-.5,.5,key+"_delay")
            if at<=previous_side[key]+1e-7 or at < 0 or at>n:
                raise ValueError(f"担当者は {b} 拍の {key}_delay を調整して、片手ごとの着点を曲の範囲で昇順にしてください。")
            previous_side[key]=at
            if key+"_arc" in h:
                arc=h[key+"_arc"]
                if not isinstance(arc,list) or len(arc)!=3:
                    raise ValueError(f"担当者は {key}_arc に外向き、前方、上方の変位を指定してください。")
                for v in arc:
                    _number(v,-.75,.75,key+"_arc")
    _number(plan.get("stage_radius",1.6),.35,8,"stage_radius")
    if "stance" in plan:
        stance=plan["stance"]
        if not isinstance(stance,dict) or set(stance)!={"l","r"}:
            raise ValueError("担当者は stance に l、r の初期位置を指定してください。")
        for row in stance.values():
            if not isinstance(row,list) or len(row)!=3:
                raise ValueError("担当者は stance に右方向、前方向、足の向きの順に値を指定してください。")
            _number(row[2],-75.,75.,"stance.yaw")
            if math.hypot(*[_number(v,-8.,8.,"stance") for v in row[:2]])>plan.get("stage_radius",1.6):
                raise ValueError("担当者は初期位置を舞台の範囲内に置いてください。")
        if not .125<=math.dist(stance["l"][:2],stance["r"][:2])<=1.12:
            raise ValueError("担当者は両足の初期間隔を脚長の 0.125 倍から 1.12 倍の範囲にしてください。")
    footprints=plan.get("footprints",[])
    if not isinstance(footprints,list):
        raise ValueError("担当者は footprints に着地の配列を指定してください。")
    last=0.
    for step in footprints:
        if not isinstance(step,dict) or step.get("side") not in ("l","r"):
            raise ValueError("担当者は各着地の side に l または r を指定してください。")
        t=_number(step.get("beat"),0,n,"footprint.beat")
        duration=_number(step.get("air",.6),.24,2.2,"air")
        if "rock" in step and "roll" not in step:
            raise ValueError("担当者は足の傾きを変える時間 rock に加えて、roll で離地と着地の傾きを指定してください。")
        if "roll" in step:
            if not isinstance(step["roll"],list) or len(step["roll"])!=2:
                raise ValueError("担当者は roll に離地時、着地時の足の傾きを度で指定してください。")
            first,final=step["roll"]
            _number(first,-18.,32.,"roll")
            _number(final,-18.,32.,"roll")
            before,after=rock_times(step)
            _number(before,.12,1.,"rock")
            _number(after,.12,1.,"rock")
            if (first and t-duration<before-1.e-7) or (final and t+after>n+1.e-7):
                raise ValueError(f"担当者は {t} 拍の足の傾きの開始から終了までを曲の中に収めてください。")
        index=section_index(plan,t-1e-7)
        if t>=n or t-duration<max(last,phrases[index]["start"])-1e-7:
            raise ValueError(f"担当者は {t} 拍の着地の離地を前の着地とフレーズ開始の後に置き、曲の終端より前に着地させてください。")
        _number(step.get("lift",.075),.01,.5,"lift")
        _number(step.get("yaw",0.),-2880,2880,"yaw")
        _number(step.get("pitch",0.),-38.,55.,"footprint.pitch")
        _number(step.get("apex",.5),.25,.75,"apex")
        _number(step.get("midpoint",.5),.35,.65,"midpoint")
        _number(step.get("transfer",.44),.25,.70,"transfer")
        _number(step.get("inset",.058),-.08,.16,"inset")
        if "swing" in step:
            if not isinstance(step["swing"],list) or len(step["swing"])!=2:
                raise ValueError("担当者は swing に画面右と前方の移動量を脚長に対する比率で指定してください。")
            for v in step["swing"]:
                _number(v,-.85,.85,"swing")
        u=_number(step.get("x"),-8,8,"x")
        v=_number(step.get("front"),-8,8,"front")
        if math.hypot(u,v)>plan.get("stage_radius",1.6):
            raise ValueError(f"担当者は {t} 拍の着点を舞台の半径内に置いてください。")
        last=t
    validate_heel_lifts(plan,n)
    from .kneel import validate_kneels
    validate_kneels(plan,n)
    if "body_accents" in plan:
        from .body_accents import validate_accents
        validate_accents(plan,n)
    if "arm_waves" in plan:
        from .interpretation import validate_waves
        validate_waves(plan,n)
    if not isinstance(plan.get("edits",[]),list) or not isinstance(plan.get("body",[]),list):
        raise ValueError("担当者は edits と body に配列を指定してください。")
    for edit in plan.get("edits",[]):
        if not isinstance(edit,dict) or not isinstance(edit.get('joint'),str) or not edit['joint'] or not isinstance(edit.get("degrees"),list) or len(edit["degrees"])!=3:
            raise ValueError("担当者は edits に関節名 joint、拍 beat、三軸の degrees を指定してください。")
        _number(edit.get("beat"),0,n,"beat")
        _number(edit.get("radius",.5),.02,n,"radius")
        for val in edit["degrees"]:
            _number(val,-150,150,"degrees")
    previous=-1.
    for item in plan.get("body",[]):
        if not isinstance(item,dict):
            raise ValueError("担当者は body に拍と姿勢の組を並べてください。")
        at=_number(item.get("beat"),0,n,"body.beat")
        if at<=previous:
            raise ValueError("担当者は body の各拍を重複させずに昇順で指定してください。")
        previous=at
        for name,value in item.items():
            if name=="beat":
                continue
            if name not in BOUNDS:
                raise ValueError(f"担当者は body の項目 {name} を {list(BOUNDS)} から選んでください。")
            _number(value,*BOUNDS[name],name)
    return plan


def plan_choreography(score, intent=None, *, style="pop", variation=0):
    score=copy.deepcopy(validate_score(score))
    intent=copy.deepcopy(intent) if intent is not None else {}
    if (not isinstance(intent,dict) or not isinstance(intent.get("motifs",{}),dict)
        or not isinstance(intent.get("sections",{}),dict) or not isinstance(intent.get("cues",[]),list)
        or not all(isinstance(v,dict) for v in intent.get("sections",{}).values())
        or not all(isinstance(v,dict) for v in intent.get("cues",[])) or type(variation)!=int):
        raise ValueError("担当者は intent、motifs、sections に項目名と値の組を、cues に動作の配列を、variation に整数を指定してください。")
    from . import staging
    staged=staging.enabled(score,intent)
    full=intent.get("phrasing","full")=="full"
    style=intent.get("style",style)
    if not isinstance(style,str) or style not in STYLES:
        raise ValueError(f"担当者は style に {list(STYLES)} のいずれかを指定してください。")
    if "arrangement" in intent or "sequences" in intent or "gestures" in intent:
        from .sequence import arrange
        if "arrangement" not in intent or "motifs" in intent:
            raise ValueError("担当者は sequences と arrangement を組み合わせて指定してください。motifs は通常の自動計画で使用できます。")
        return arrange(score,intent,style,variation)
    phrases=[]
    hands=[]
    repeats={}
    counts={}
    motifs=intent.get("motifs",{})
    patterns={**CELLS,**motifs}
    if any(not isinstance(rows,(list,tuple)) or not rows for rows in patterns.values()):
        raise ValueError("担当者は motifs に空でない動作の配列を指定してください。")
    overrides=intent.get('sections',{})
    for sec in score['sections']:
        name,role=sec['name'],sec["role"]
        counts[role]=counts.get(role,0)+1
        part={**sec,**overrides.get(role,{}),**overrides.get(name,{})}
        kind=part.get("style",style)
        if not isinstance(kind,str) or kind not in STYLES:
            raise ValueError(f"区間 {name} の様式が不明です。担当者は {list(STYLES)} から選択してください。")
        _number(part['energy'],0,1,"energy")
        if any(sec[k]!=part[k] for k in ("start","end","name","role")):
            raise ValueError("担当者は楽曲の区間の開始、終了、名称、役割を score で修正してください。")
        main,answer,soft,expand,step,groove,phase,sharp=STYLES[kind]
        group=part.get('theme',role)
        if not isinstance(group,str):
            raise ValueError("担当者は theme に共通する主題の名称を記入してください。")
        nth=repeats.get(group,0)
        repeats[group]=nth+1
        size=part.get("phrase_beats",8)
        if type(size)!=int or not 1<=size<=32:
            raise ValueError("担当者は phrase_beats に 1 から 32 の整数を指定してください。")
        for i,start in enumerate(range(part['start'],part['end'],size)):
            end=min(part['end'],start+size)
            n=end-start
            k=i%4
            seq={
                'intro':('quiet',soft), 'verse':((soft,answer,soft,expand)[k],('breathe',soft,'answer','circle')[k]),
                'build':(soft if not i else expand,'rise'), 'chorus':(main,answer if k%2==0 else expand),
                'bridge':('breathe',expand), 'break':('pulse' if part['energy']>.25 else 'quiet','rock' if part['energy']>.25 else 'listen'),
                'outro':('breathe','close') if n>4 else ('close',)
            }[role]
            if k==2 and role=='chorus':
                seq=(answer,main)
            seq=part.get("motifs",list(seq))
            if not isinstance(seq,list) or not seq or any(not isinstance(a,str) or a not in patterns for a in seq):
                raise ValueError(f"担当者は {name} の motifs に既存のまとまりか追加定義した動作名を並べてください。")
            energy=part['energy']
            if role=="build":
                energy*=.79+.26*(end-part["start"])/(part["end"]-part["start"])
            if "energy" in score and role not in ("chorus","break"):
                energy=.75*energy+.25*sum(score['energy'][start:end])/n
            energy=round(max(.0,min(1.,energy)),4)
            lead=part.get("lead",("r","l")[(variation+(i%2 if role!="chorus" else int(k==2)))%2])
            foot=part.get("footwork",intent.get("footwork"))
            if foot is None:
                foot={"intro":"sway" if i else "still","verse":("groove",step,"tap","diagonal")[k],
                      "build":"march" if not i else "diagonal","chorus":(step,"diagonal",step,"pivot")[k],
                      "break":"still" if energy<.25 else "kick","bridge":"travel","outro":"sway"}[role]
                if full and n>=6:
                    if role=="verse" and k==0:
                        foot="wide" if kind in ("hiphop","kpop") else "sway" if kind=="lyrical" else "groove"
                    if role=="chorus" and k==1:
                        foot="wide"
                    if role=="break" and .25<=energy<=.72:
                        foot="wide"
            yaw=part.get("yaw",(-1 if lead=="r" else 1)*([0,12,0,-10][k]+(8 if nth%2 and role=="chorus" else 0)))
            travel=part.get("travel",([.24,-.04] if i%2==0 else [-.24,.04]) if foot=="travel" else [0,0])
            p=dict(start=start,end=end,name=name,role=role,style=kind,energy=energy,footwork=foot,
                   groove=part.get("groove",groove),lead=lead,phase=part.get('phase',phase),sharpness=part.get("sharpness",sharp),
                   bounce=part.get("bounce",1.),stride=part.get("stride",1.),yaw=yaw,travel=travel,
                   lean=part.get("lean",[0.,0.]),motif="/".join(seq),repeat=nth,theme=group)
            phrases.append(p)
            if staged:
                continue
            for c,b0 in enumerate(range(start,end,4)):
                motif=seq[c%len(seq)]
                reverse=(lead=="l")^(c%2==1)^(variation%4>=2 and role!="chorus")
                for row in patterns[motif]:
                    if not isinstance(row,(list,tuple)) or len(row) not in (3,4):
                        raise ValueError(f"担当者は {motif} の各行に拍、主な手、反対の手、任意の保持拍を指定してください。")
                    t,a,b=row[:3]
                    _number(t,0,3.999,"motif beat")
                    if b0+t>=end:
                        continue
                    if nth and isinstance(a,str) and t==0 and (c%2==0 or i%2==1):
                        a=LIFT.get(a,a) if nth%3 else a
                    if variation%3==1 and role=='verse' and isinstance(b,str) and t>0:
                        b=LIFT.get(b,b)
                    key=(t==0 and role in ("chorus","outro","break")) or (motif=="close" and t>2)
                    hold=row[3] if len(row)==4 else (.36 if key else .025 if sharp<.45 else .11)
                    if role=="outro" and b0+t>end-1.8:
                        hold=max(hold,end-b0-t)
                    hands.append(dict(beat=round(b0+t,5),l=a if reverse else b,r=b if reverse else a,
                                      hold=round(hold,4),accent=key,intensity=1.,motif=motif))
    plan=dict(schema="astra.plan/1",score=score,phrases=phrases,hands=hands,
              stage_radius=intent.get("stage_radius",1.6),character=intent.get('character',''),
              concept=intent.get("concept",""),variation=variation,edits=intent.get("edits",[]))
    if staged:
        _number(plan["stage_radius"],.35,8,"stage_radius")
        staging.compose(plan,intent)
        hands=plan["hands"]
    else:
        plan["body"]=intent.get("body",design(phrases) if full else [])
    n=len(score["times"])-1
    given={c["beat"] for c in intent.get("cues",[]) if "action" in c} if staged else set()
    given.update(c["beat"] for c in plan.get("auto_cues",[]))
    details={}
    for cue in [*score.get("accents",[]),*intent.get("cues",[])]:
        t=_number(cue.get("beat"),0,n,"cue beat")
        if not hands:
            break
        anchor=min(hands,key=lambda h:abs(h['beat']-t))
        keys=("l","r","hold","intensity","label","settle","gaze_settle","flow","l_line","r_line","l_arc","r_arc",
              "l_delay","r_delay","l_fingers","r_fingers")
        changes={k:cue[k] for k in keys if k in cue}
        if changes:
            if anchor["beat"]==t and changes.keys() <= {"l_fingers","r_fingers","gaze_settle"}:
                # 指や顔の保持だけを変えた場合、処理は手首の通過時刻と前後の動作を保ちます。
                anchor.update(changes)
                if staged and (t not in given or t in details):
                    details.setdefault(t,{}).update(changes)
                given.add(t)
                continue
            details.pop(t,None)
            new={**anchor,**changes,"beat":t,"accent":True,"motif":"cue"}
            if staged:
                for side in "lr":
                    if side+"_delay" not in cue:
                        new[side+"_delay"]=0.
            # 処理は近くの自動着点だけを置き換え、別の拍に指定された合図を残します。
            hands=[h for h in hands if abs(h["beat"]-t)>.35 or
                   (staged and h["beat"]!=t and h["beat"] in given)]+[new]
            given.add(t)
            hands.sort(key=lambda h:h['beat'])
        elif abs(anchor['beat']-t)<=.28:
            if not staged and cue.get('kind') in ("vocal","melody") and cue.get("strength",1.)>.6:
                if all(h==anchor or abs(h["beat"]-t)>.42 for h in hands):
                    anchor['beat']=t
                    anchor['accent']=True
            anchor["intensity"]=round(1+.11*cue.get("strength",1.),4)
    if staged:
        from .transitions import connect_accents
        connect_accents(plan, hands, given.difference(details))
        for hand in hands:
            if hand["beat"] in details:
                hand.update(details[hand["beat"]])
        staging.route_hands(hands)
    plan["hands"]=hands
    if "footprints" in intent:
        plan["footprints"]=intent["footprints"]
    if "stance" in intent:
        plan["stance"]=intent["stance"]
    if "jumps" in intent:
        plan["jumps"]=intent["jumps"]
    if "spins" in intent:
        plan["spins"]=intent["spins"]
    if "heel_lifts" in intent:
        plan["heel_lifts"]=intent["heel_lifts"]
    if "kneels" in intent:
        plan["kneels"]=intent["kneels"]
    if "expression" in intent:
        plan["expression"]=intent["expression"]
    if "shots" in intent:
        plan["shots"]=intent["shots"]
    return validate_plan(plan)
