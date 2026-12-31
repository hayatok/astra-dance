"""制作処理はリグ付きファイルと動作を受け取り、編集用シーン、検査結果、確認用映像を出力します。"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import tempfile
from urllib.parse import unquote,urlsplit

from PIL import Image
import numpy as np

from .bridge import run_blender
from .camera import camera_track
from .channels import shape_conflicts
from .coverage import coverage
from .diagram import iter_diagrams
from .expression import expression_tracks
from .io import read,write,fresh,fingerprint,available
from .motion import validate_motion
from .refine import motion_id
from .regions import objects, restricted, validate_parts
from .video import columns,encode_video,open_frame,sheet


def _frames(m,frames):
    chosen=list(range(1,m["frames"]+1) if frames is None else frames)
    if not chosen or any(type(f)!=int or not 1<=f<=m["frames"] for f in chosen):
        raise ValueError(f"担当者は 1 から {m['frames']} までの整数のフレーム番号を指定してください。")
    return chosen


def _motion(m):
    return validate_motion(m if isinstance(m,dict) else read(m))


def _model_id(model):
    # glTF の外部バッファには形状やウェイトが入るため、処理は本体と外部ファイルの両方を照合します。
    path=Path(model)
    def digest(file):
        with file.open("rb") as fp:
            return hashlib.file_digest(fp,"sha256").hexdigest()
    source=digest(path)
    if path.suffix.lower()!=".gltf":
        return source
    doc=json.loads(path.read_text(encoding="utf-8-sig"))
    parts={}
    for row in doc.get("buffers",[]):
        uri=row.get("uri","")
        if not uri or uri.lower().startswith("data:"):
            continue
        parsed=urlsplit(uri)
        name=Path(unquote(parsed.path))
        if parsed.scheme or parsed.netloc or name.anchor or not name.parts:
            raise ValueError("担当者は glTF の外部バッファにローカルの相対パスを指定してください。")
        parts[uri]=digest(path.parent/name)
    return fingerprint([source,parts]) if parts else source


def _apply(model,motion,*,blender=None,log=None,**job):
    m=_motion(motion)
    tracks=expression_tracks(m)
    view=job.get("preview") or job.get("scene") or {}
    if view.get("camera")=="mv" or "mv" in view.get("views",[]):
        job["camera_track"]=camera_track(m,view["width"],view["height"])
    if log:
        available(log)
    with tempfile.TemporaryDirectory(prefix="astra-motion-") as temp:
        file=write(Path(temp)/"motion.json",m,False) if isinstance(motion,dict) else Path(motion).resolve(strict=True)
        result=run_blender("apply",model,blender=blender,log=log,armature=m["rig"]["armature"],motion=file,
                           channels=tracks,**job)
    if "mesh" in result or "verification" in result:
        result["appearance_id"]=fingerprint(tracks)
    if "control_properties" in result:
        result["shape_conflicts"]=shape_conflicts(m["rig"],result.pop("control_properties"))
    if "external" in m:
        result["external"]=m["external"]
    if "verification" in result or "mesh" in result or "screen_regions" in result:
        result["model_id"]=_model_id(model)
    if "verification" in result or "mesh" in result:
        result["coverage"]=coverage(m,verification=result.get("verification"),audit=result.get("mesh"))
    return dict(**result,plan_id=m['plan_id'],motion_id=motion_id(m),rig_id=m["rig"]["signature"])


def _studio(value,engine="eevee"):
    if value is None or isinstance(value,bool):
        return bool(value)
    if value not in ("daylight","runway") or engine not in ("eevee","cycles"):
        raise ValueError("担当者は舞台に daylight または runway を指定し、EEVEE または Cycles で撮影してください。")
    return value


def apply_motion(model,motion,output,*,stride=8,blender=None,log=None,studio=False,camera=None,width=960,height=1080,
                 morphs=False,audio=None):
    dest=Path(output)
    studio=_studio(studio)
    if dest.suffix.lower() not in (".blend",".glb",".fbx"):
        raise ValueError("担当者は保存するファイルの拡張子を .blend、.glb、.fbx から選んでください。")
    if audio is not None:
        if dest.suffix.lower()!=".blend":
            raise ValueError("担当者は音源を一緒に保存するとき、出力先に .blend を指定してください。")
        if str(audio).startswith(("//","\\\\")) or not Path(audio).is_file() or str(Path(audio).resolve()).startswith(("//","\\\\")):
            raise ValueError("担当者は --audio に手元で再生できる音源ファイルを指定してください。")
        audio=str(Path(audio).resolve())
    if type(morphs)!=bool or (morphs and dest.suffix.lower()!=".glb"):
        raise ValueError("担当者は表情の重みを保存して検算する場合に --morphs と .glb を指定してください。")
    if type(stride)!=int or stride<0:
        raise ValueError("担当者は検査の間隔に 0 以上の整数を指定してください。")
    if camera not in (None,"front","three","side","back","mv","source"):
        raise ValueError("担当者は有効なカメラ名を指定してください。")
    if studio or camera:
        if dest.suffix.lower()!=".blend":
            raise ValueError("担当者は撮影設定を含める場合に .blend を選んでください。")
        _dimensions(width,height)
    with fresh(dest) as temp:
        result=_apply(model,motion,output=temp,stride=stride,blender=blender,log=log,morphs=morphs,
                      scene=dict(studio=studio,camera=camera,width=width,height=height,audio=audio))
        if dest.suffix.lower()==".glb":
            result["output_id"]=_model_id(temp)
    return dict(**result,output=str(dest))


def verify_model(model,motion,*,stride=1,blender=None,log=None):
    if type(stride)!=int or stride<1:
        raise ValueError("担当者は検査の間隔に正の整数を指定してください。")
    return _apply(model,motion,stride=stride,blender=blender,log=log)


def verify_glb(model,result,*,frames=None,pair=None,active_above=None,blender=None,log=None):
    """処理は書き出し記録と同じ GLB を新しいシーンに読み込み、表情を再生して検算します。"""
    if Path(model).suffix.lower()!=".glb" or not isinstance(result,dict) or result.get("output_id")!=_model_id(model):
        raise ValueError("担当者は同じ GLB と書き出し時の --result の記録を指定してください。")
    info=result.get("morphs")
    if (not isinstance(info,dict) or type(info.get("fps"))!=int or not 12<=info["fps"]<=120
            or type(info.get("frames"))!=int or not 1<=info["frames"]<=150000):
        raise ValueError("担当者はフレーム数と速度を記録した GLB の書き出し結果を指定してください。")
    selected=_frames(info,frames)
    if selected!=sorted(set(selected)):
        raise ValueError("担当者は再生するフレームを昇順で一度ずつ指定してください。")
    groups={}
    if pair is not None or active_above is not None:
        if (type(active_above) not in (float,int) or not np.isfinite(active_above)
                or not isinstance(pair,(tuple,list)) or len(pair)!=2 or not all(isinstance(k,str) for k in pair)):
            raise ValueError("担当者は --pair に二つの制御元と、--active-above に同時使用を数える重みの下限を指定してください。")
        seen=set()
        for label in pair:
            targets=[]
            for key in label.split(","):
                links=info["sources"].get(key,{}).get("targets",[])
                if not links or key in seen:
                    raise ValueError(f"担当者は {key} の指定を確認し、照合できた異なる制御元を選んでください。")
                seen.add(key)
                targets.extend([v["node"],v["index"]] for v in links)
            groups[label]=targets
        g,h=groups.values()
        if set(map(tuple,g)) & set(map(tuple,h)):
            raise ValueError("両方の制御元が同じ形状を動かします。担当者は重複のない制御元を選んでください。")
    if log:
        available(log)
    checked=run_blender("verify_glb",model,blender=blender,log=log,fps=info["fps"],frames=selected,
                        count=info["frames"],groups=groups,active_above=active_above)
    return dict(**checked,output_id=result["output_id"],motion_id=result.get("motion_id"),export_status=info["status"])


def audit_mesh(model,motion,config,*,frames=None,blender=None,log=None,resume_dir=None,batch_size=None,progress=None):
    m=_motion(motion)
    if not isinstance(config,dict):
        raise ValueError("担当者は検査の設定を JSON オブジェクトで渡してください。")
    def names(items):
        return isinstance(items,list) and items and all(isinstance(s,str) and s for s in items)
    groups=config.get('parts',{})
    validate_parts(groups)
    pairs=config.get('pairs',[])
    soles=config.get('soles',{})
    knees=config.get('knees',{})
    if "knees" in config and (not isinstance(knees,dict) or not knees or not set(knees)<=set("lr") or
                              not all(names(v) for v in knees.values())):
        raise ValueError("担当者は knees の l または r に、膝の表面を調べるメッシュ名の空でない配列を指定してください。")
    track=config.get("track_soles",False)
    isolate=config.get("isolate_parts",False)
    if type(isolate)!=bool or (isolate and not (pairs or soles or knees)):
        raise ValueError("担当者は isolate_parts に真偽値を指定してください。予備検査には pairs、soles、knees のいずれかが必要です。")
    if (type(track)!=bool or not (pairs or soles or knees or track) or not isinstance(groups,dict) or not isinstance(pairs,list) or
        not isinstance(soles,dict) or not set(soles)<=set("lr") or
        not all(names(v) for v in soles.values())):
        raise ValueError("担当者は物体の組を parts と pairs に、靴底を soles に、膝を knees に指定できます。靴底の自動追跡には track_soles を true にしてください。")
    if any(len(items)!=len(set(items)) for items in [*soles.values(),*knees.values()]):
        raise ValueError("担当者は parts、soles、knees の各リストで重複する物体名を一つにまとめてください。")
    for row in pairs:
        if not names(row) or len(row)!=2 or len(set(row))!=2 or set(row)-groups.keys():
            raise ValueError("担当者は比較する異なる二つの部位を parts に登録してください。")
        left,right=(groups[k] for k in row)
        if set(objects(left)) & set(objects(right)) and (not restricted(left) or not restricted(right) or left==right):
            raise ValueError("担当者は物体名が重複する場合、両方の部位に異なる頂点の選択条件を指定してください。")
    schedule=_frames(m,config.get('frames') if frames is None else frames)
    opts=dict(parts=groups,pairs=pairs,soles=soles,frames=sorted(set(schedule)),track_soles=track)
    if "outline_materials" in config:
        outlines=config["outline_materials"]
        if (not pairs or not names(outlines) or any(not name.strip() for name in outlines)
                or len(set(outlines))!=len(outlines)):
            raise ValueError("担当者は pairs を指定し、outline_materials に輪郭線専用の材質名を重複のない配列で指定してください。")
        opts["outline_materials"]=sorted(outlines)
    if "contact_camera" in config:
        camera=config["contact_camera"]
        if (not pairs or isolate or not isinstance(camera,dict) or camera.keys()-{"name","max_samples"}
                or not isinstance(camera.get("name"),str) or not camera["name"].strip()
                or type(camera.get("max_samples",3))!=int or not 1<=camera.get("max_samples",3)<=8):
            raise ValueError("担当者は pairs を選び、isolate_parts を無効にして、contact_camera の name にシーンのカメラ名を指定してください。max_samples には 1〜8 の整数を指定できます。")
        opts["contact_camera"]={"name":camera["name"],"max_samples":camera.get("max_samples",3)}
    if knees:
        opts["knees"]=knees
    if isolate:
        opts["isolate_parts"]=True
    if batch_size is not None and (not resume_dir or type(batch_size)!=int or not 1<=batch_size<=150000):
        raise ValueError("担当者は --batch-size に 1 から 150000 の整数を指定し、--resume-dir も指定してください。")
    session=None
    if resume_dir is not None:
        if len(schedule)!=len(set(schedule)):
            raise ValueError("再開を伴う検査の範囲が重複しています。担当者は各フレームを一度だけ指定してください。")
        digest=_model_id(model)
        session=dict(folder=Path(resume_dir).resolve(),size=batch_size or 240,identity=dict(
              schema="astra.mesh-session/1",revision=2,model=digest,motion=fingerprint(m),
            config=fingerprint(opts),channels=fingerprint(expression_tracks(m))))
    result=_apply(model,motion,blender=blender,log=log,audit=opts,session=session,progress=progress)
    result["mesh"]["config_id"]=fingerprint(opts)
    if result["mesh"].get("unmatched_outline_materials"):
        result["mesh"].setdefault("warnings",[]).append(
            "検査対象の物体に指定した輪郭材質の一部がありません。担当者は unmatched_outline_materials の名前を確認してください。")
    return result


def _dimensions(width,height):
    if any(type(v)!=int or v<128 or v>8192 or v%2 for v in (width,height)):
        raise ValueError("担当者は幅と高さに 128 から 8192 の偶数の画素数を指定してください。")


def _views(views,diagram):
    valid=("front","side","three","back") if diagram else ("front","side","three","back","mv","source")
    if isinstance(views,str):
        views=views.split(",")
    if not views or len(set(views))!=len(views) or any(v not in valid for v in views):
        raise ValueError(f"担当者は視点を {valid} から重複なく指定してください。")
    return list(views)


@contextmanager
def _image_folder(cache):
    if cache is None:
        with tempfile.TemporaryDirectory(prefix='astra-preview-') as f:
            yield Path(f)
    else:
        out=Path(cache).resolve()
        out.mkdir(exist_ok=True,parents=True)
        yield out


def _frame_path(folder,view,frame):
    return folder/f"{view}-{frame:06d}.png"


def _from_scene(model,motion,m,folder,options,blender,log):
    signature=_model_id(model)
    stamp=dict(source=signature,motion=motion_id(m),appearance=fingerprint(expression_tracks(m)),
        camera=fingerprint(camera_track(m,options["width"],options["height"])) if "mv" in options["views"] else None,
        options={k:v for k,v in options.items() if k not in ("folder","frames","views")})
    if options["engine"]=="quick":
        stamp["quick_revision"]=2
    manifest=folder/"manifest.json"
    if manifest.is_file():
        previous=read(manifest)
        if "quick_revision" in stamp and isinstance(previous,dict) and previous.get("quick_revision")!=stamp["quick_revision"]:
            raise ValueError("保存した画像と今回の簡易描画の方式が異なります。担当者は --cache に新しい保存場所を指定してください。")
        if previous!=stamp:
            raise ValueError("画像の保存場所には別の設定の結果があります。担当者は新しい保存場所を指定してください。")
    elif any(folder.iterdir()):
        raise ValueError("担当者は空の作業用ディレクトリか、同じシーンで作成した画像の保存場所を指定してください。")
    else:
        write(manifest,stamp)
    todo=set()
    for view in options["views"]:
        for f in options["frames"]:
            path=_frame_path(folder,view,f)
            if path.is_symlink() or path.exists() and not path.is_file():
                raise ValueError("担当者は通常の画像ファイルだけを使用してください。")
            if not path.is_file():
                todo.add(f)
            else:
                with Image.open(path) as file:
                    if file.size!=(options['width'],options['height']):
                        raise ValueError(f"保存した画像 {path} の大きさが異なります。担当者は新しい保存場所を指定してください。")
                    file.verify()
    if todo:
        result=_apply(model,motion,blender=blender,log=log,preview=dict(options,frames=sorted(todo),folder=folder))
        if result and result.get("warnings"):
            options["warnings"]=result["warnings"]
    for f in options["frames"]:
        yield columns([open_frame(_frame_path(folder,view,f)) for view in options["views"]],
                      options["views"] if len(options["views"])>1 else None)


def _diagrams(m,chosen,views,width,height,trail):
    readers=[iter_diagrams(m,chosen,view=view,width=width,height=height,trail=trail) for view in views]
    for group in zip(*readers,strict=True):
        yield columns(group)


def focus_frames(motion,report,limit=12):
    m=_motion(motion)
    if report.get("motion_id")!=motion_id(m):
        raise ValueError("評価と動作が一致しません。担当者は評価を再実行してください。")
    chosen=[]
    for item in report["issues"]:
        peak=item.get("peak_frame",sum(item["frames"])//2)
        if peak not in chosen:
            chosen.append(peak)
    if not chosen:
        for h in m["plan"]["hands"]:
            if h.get('accent'):
                chosen.append(min(m["frames"],int(np.searchsorted(m["beat"],h["beat"]))+1))
    return sorted(chosen[:limit]) or [1,m["frames"]]


def problem_clip(motion,report,*,problem=1,padding=.5):
    """処理は選んだ指摘区間の前後に指定した秒数を加え、動画に使うフレームを返します。"""
    m=_motion(motion)
    if report.get("motion_id")!=motion_id(m):
        raise ValueError("担当者はこの動作から作った画角または動作の検査結果を選択してください。")
    if type(problem)!=int or not 1<=problem<=len(report["issues"]):
        raise ValueError("担当者は --problem に issues の先頭を 1 と数えた指摘番号を指定してください。")
    if type(padding) not in (int,float) or not np.isfinite(padding) or not 0<=padding<=60:
        raise ValueError("担当者は --padding に前後の秒数を 0 から 60 で指定してください。")
    start,end=report["issues"][problem-1]["frames"]
    extra=round(padding*m["fps"])
    return list(range(max(1,start-extra),min(m["frames"],end+extra)+1))


def _highlight_selection(m, frames, kinds, limit, padding, video):
    from .highlights import select_highlights
    if type(padding) not in (float, int) or not 0 <= padding <= 60:
        raise ValueError("担当者は見せ場の前後に加える長さを 0 秒から 60 秒で指定してください。")
    a, b = 1, m["frames"]
    if frames is not None:
        chosen = _frames(m, frames)
        if not np.all(np.diff(chosen) == 1):
            raise ValueError("担当者は見せ場を探す範囲に、連続するフレームを一つの区間で指定してください。")
        a, b = chosen[0], chosen[-1]
    marks = select_highlights(m, limit=limit, kinds=None if kinds == [] else kinds, frames=[a,b])
    if not marks:
        raise ValueError("試写処理は指定区間で対象の動作を見つけられません。担当者は区間か見せ場の種類を変更してください。")
    extra = round(padding * m["fps"]) if video else 0
    clips = []
    for mark in marks:
        start, end = max(a, mark["frame"] - extra), min(b, mark["frame"] + extra)
        if clips and start <= clips[-1][1] + 1:
            clips[-1][1] = max(clips[-1][1], end)
        else:
            clips.append([start, end])
    return marks, clips, [i for first,last in clips for i in range(first, last+1)]


def _reprise_frames(m, selection):
    """処理は初回の各フレームが示す拍を、再演で同じ拍が来る時刻へ変換します。"""
    score = m["plan"]["score"]
    if not isinstance(selection, (list, tuple)):
        raise ValueError("担当者は初回の開始拍、再演の開始拍、長さの 3 個の値を指定してください。")
    if len(selection) == 0:
        pairs = (score.get("analysis") or {}).get("phrase_returns")
        if (not isinstance(pairs, list) or not pairs or not isinstance(pairs[0], dict)
                or not isinstance(pairs[0].get("starts"), list)):
            raise ValueError(
                "拍時刻表には反復の候補がありません。担当者は --reprise の後に初回の開始拍、"
                "再演の開始拍、比較する拍数を指定してください。"
            )
        pair = pairs[0]
        selection = [*pair.get("starts", []), pair.get("beats")]
    times = np.asarray(score["times"], dtype=float)
    beats = np.arange(len(times))
    if len(selection) != 3 or not all(type(x) in (int, float) and np.isfinite(x) for x in selection):
        raise ValueError("担当者は --reprise に初回の開始拍、再演の開始拍、比較する拍数を順に指定してください。")
    first, second, length = selection
    if not (0 <= first < second and 0 < length <= len(times) - 1 - second):
        raise ValueError("担当者は二つの開始拍を昇順に並べ、両区間が曲に収まる正の拍数を指定してください。")
    rate = m["fps"]
    start, end = np.ceil(np.interp([first, first + length], beats, times) * rate - 1e-8).astype(int)
    # 初回は元の再生時刻を保ちます。再演は元の整数フレームだけを使い、姿勢を補間しません。
    left = np.arange(start, min(end, m["frames"]))
    if not len(left):
        raise ValueError("初回の区間には画像がありません。担当者は比較する拍数を増やしてください。")
    target = np.interp(left / rate, times, beats) - first + second
    seconds = np.interp(target, beats, times)
    right = np.minimum(np.rint(seconds * rate).astype(int), m["frames"] - 1)
    used = 1 + int(np.count_nonzero(np.diff(right)))
    info = dict(
        starts=[first, second], beats=length, frames=[[int(x[0])+1, int(x[-1])+1] for x in (left, right)],
        repeated=len(left)-used, skipped=int(right[-1]-right[0]+1)-used,
        max_error_ms=round(float(np.max(np.abs(seconds-right/rate)))*1000, 4),
        note="処理は左の時刻に合わせて右の画像を選びました。担当者は再演本来の速度と音を元の試写で確認してください。",
    )
    return (np.column_stack((left, right)).ravel()+1).tolist(), info


def _reprise_columns(m, frames, source):
    images = iter(source)
    for i in range(0, len(frames), 2):
        labels = [f"B {float(m['beat'][n-1]):.2f}    F {n}" for n in frames[i:i+2]]
        yield columns([next(images), next(images)], labels)


def render_preview(motion,output,*,model=None,frames=None,views=("front",),width=720,height=900,
                   engine="eevee",samples=8,studio=None,speed=1.,trail=.35,cache=None,blender=None,
                   crf=17,log=None,framing=None,sheet_cols=4,selection=12,highlights=None,padding=.5,audio=None,
                   reprise=None,segments=None):
    m=_motion(motion)
    panorama=_views(views,model is None)
    dest=available(output)
    ext=dest.suffix.lower()
    _dimensions(width,height)
    if type(samples)!=int or not 1<=samples<=4096 or not .125<=speed<=2 or not 1<=selection<=96 or not 0<=trail<=3:
        raise ValueError("担当者は試料数、再生速度、一覧の件数、軌跡の秒数を確認してください。")
    if engine not in ("eevee","cycles","workbench","quick","source"):
        raise ValueError("担当者は描画方式に eevee、cycles、workbench、quick、source のいずれかを指定してください。")
    if framing is not None:
        if (not isinstance(framing,dict) or type(framing.get("height")) not in (float,int)
                or not .3<=framing["height"]<=12):
            raise ValueError("担当者は固定カメラの height に身長の 0.3 から 12 倍の画面縦幅を指定してください。")
        center=framing.get("center",[0.,0.,.5])
        if (not isinstance(center,(tuple,list)) or len(center)!=3
                or not all(type(v) in (float,int) and np.isfinite(v) for v in center)):
            raise ValueError("担当者は固定カメラの center に有限の座標を三つ指定してください。")
    marks, clips = [], []
    if segments is not None:
        if ext != ".mp4" or frames is not None or highlights is not None or reprise is not None or not segments:
            raise ValueError("担当者は複数区間の試写で segments だけを指定し、出力に MP4 を指定してください。")
        for a,b in segments:
            if type(a)!=int or type(b)!=int or not 1<=a<=b<=m["frames"] or clips and a<=clips[-1][1]:
                raise ValueError("担当者は試写の開始と終了フレームを再生範囲内で重ならないように昇順で指定してください。")
            clips.append([a,b])
        frames=[i for a,b in clips for i in range(a,b+1)]
    if audio is not None and ext != ".mp4":
        raise ValueError("担当者は音源を動画と合わせるときに .mp4 の出力先を指定してください。")
    pair = None
    if reprise is not None:
        if ext != ".mp4" or frames is not None or highlights is not None:
            raise ValueError("担当者は --reprise を単独の区間指定として使い、出力に MP4 を指定してください。")
        frames, pair = _reprise_frames(m, reprise)
    if highlights is not None:
        marks, clips, frames = _highlight_selection(m,frames,highlights,selection,padding,ext==".mp4")
    if frames is None and ext==".png":
        frames=np.rint(np.linspace(1,m["frames"],min(selection,m["frames"]))).astype(int).tolist()
    chosen=_frames(m,frames)
    if pair:
        step=1
    elif ext==".mp4":
        step=chosen[1]-chosen[0] if len(chosen)>1 and not clips else 1
        if step<=0 or (not clips and not np.all(np.diff(chosen)==step)):
            raise ValueError("動画には一定の間隔で昇順のフレームが必要です。担当者は不連続な時点の比較に .png の一覧を指定してください。")
    elif ext!=".png" or len(chosen)>96:
        raise ValueError("担当者は動画に .mp4、96 枚以内の一覧に .png を指定してください。")
    if model is not None and studio is None:
        studio=Path(model).suffix.lower()!=".blend"
    if model is None and (cache or studio or framing):
        raise ValueError("担当者は画像保存、撮影用の照明、画角を設定する場合に対象モデルを指定してください。")
    if framing and ("mv" in panorama or "source" in panorama):
        raise ValueError("担当者は mv では shots で、source では入力シーンで画角を設定してください。")
    if framing and "view" in framing and set(panorama)!={framing["view"]}:
        raise ValueError("担当者は fit-camera と同じ方向を --views で指定してください。")
    if framing and "aspect" in framing:
        w,h=framing["aspect"]
        _dimensions(w,h)
        if w*height!=h*width:
            raise ValueError("担当者は fit-camera と同じ縦横比を指定してください。")
    opts=dict(frames=chosen,views=panorama,width=width,height=height,engine=engine,studio=_studio(studio,engine),samples=samples,framing=framing)
    with _image_folder(cache) as folder:
        source=(_diagrams(m,chosen,panorama,width,height,trail) if model is None else
                _from_scene(model,motion,m,folder,opts,blender,log))
        if pair:
            source=_reprise_columns(m,chosen,source)
        if audio is not None:
            from .video import with_audio
            ranges = pair["frames"][:1] if pair else clips or [[chosen[0],chosen[-1]+step-1]]
            result=with_audio(dest,source,audio,ranges,rate=m["fps"],step=step,speed=speed,crf=crf)
        elif ext==".mp4":
            result=encode_video(dest,source,fps=m["fps"]*speed/step,crf=crf)
        else:
            types={row["frame"]:row["kind"] for row in marks}
            data=[(f"F {i:04d}   B {float(m['beat'][i-1]):.2f}   {types.get(i,'')}",frame) for i,frame in zip(chosen,source,strict=True)]
            if len(data)==1:
                with fresh(dest) as temp:
                    data[0][1].save(temp,'PNG')
            else:
                sheet(dest,data,cols=sheet_cols,thumb=min(1200,300*len(panorama)))
            result=dict(path=str(dest),frames=chosen)
    result.update(views=panorama,kind="model" if model is not None else "diagram")
    if pair:
        result["reprise"]=pair
    if marks:
        result.update(highlights=marks,clips=clips)
    if model is not None and engine=="quick":
        result["warnings"]=opts.get("warnings",[]) or [
            "簡易描画は色、陰影、形状を省略します。担当者は最終画像を EEVEE でも確認してください。"
        ]
    return result
