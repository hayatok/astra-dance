"""CLI は実行結果の概要を標準出力に書き、中間データを指定したファイルに保存します。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys

from . import __version__
from .cli_help import SCENE_COMMANDS, operation_guide
from .io import read,write,encode,available
from .validation import KINDS,schema,validate


class Parser(argparse.ArgumentParser):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,add_help=False,allow_abbrev=False,**kwargs)
        self._positionals.title="入力"
        self._optionals.title="設定"
        self.add_argument("-h","--help",action="help",help="ツールはこの操作の説明を表示します。")

    def format_help(self):
        return super().format_help().replace("usage: ","使い方　")

    def error(self,message):
        for token,ja in [
            ("the following arguments are required:", "必要な項目がありません。対象項目は"),
            ("one of the arguments", "担当者は次の候補のいずれかを指定してください。"),
            ("unrecognized arguments:", "処理が認識できない引数は"),
            ("not allowed with argument ", "と同時に指定できない引数は "),
            ("invalid choice:", "選択肢に含まれない値は"),
            ("argument ", "対象の引数　"),
            ("choose from ", "指定できる値　"),
            ("expected one argument", "担当者は値を一つ指定してください。"),
            ("expected 2 arguments", "担当者は値を二つ指定してください。"),
            ("expected 3 arguments", "担当者は値を三つ指定してください。"),
            ("invalid int value:", "整数として扱えない値は"),
            ("invalid float value:", "数値として扱えない値は"),
        ]:
            message=message.replace(token,ja)
        raise ValueError(f"ツールは引数を解釈できません。詳細は「{message}」です。担当者は {self.prog} --help を確認してください。")


def _range(text,count,*,single=False):
    if not text:
        return None
    if not isinstance(text,str) or not re.fullmatch(r"[0-9:,]+",text):
        raise ValueError("担当者は 1 から始まるフレーム番号を指定してください。範囲には 10:40 のような表記を使います。")
    frames=[]
    for group in text.split(","):
        row=group.split(":")
        if len(row)>3 or not all(row) or (single and (len(row)>2 or "," in text)):
            raise ValueError("担当者は開始と終了を含む 10:40 のような連続範囲を指定してください。")
        a=int(row[0])
        b=int(row[1]) if len(row)>1 else a
        step=int(row[2]) if len(row)>2 else 1
        if not 1<=a<=b<=count or step<1:
            raise ValueError(f"担当者は 1 から {count} のフレームを昇順で指定してください。間隔の下限は 1 です。")
        if single:
            return [a,b]
        if len(frames)+(b-a)//step+1>150000:
            raise ValueError("担当者は選択したフレーム数を 150000 以内にしてください。")
        frames.extend(range(a,b+1,step))
    return frames


def _parser():
    from .composition import ACTIONS
    from .motion import PACING
    from .plan import STYLES
    from .refine import FIXES
    p=Parser(prog="astra-dance",formatter_class=argparse.RawDescriptionHelpFormatter,
             usage="%(prog)s [-h] [--version] 操作名 ...",
             description="担当者は design で見せたい動きと拍を決め、rehearse で案を比べます。\n"
                         "担当者は plan-choreography で選んだ案を全曲の計画に反映します。\n"
                         "担当者は run で初稿をまとめて作成することもできます。\n"
                         "既に動作がある場合、担当者は render-preview で試写できます。\n"
                         "担当者は astra-dance 操作名 --help で各操作の引数を確認できます。")
    p.add_argument("--version",action="version",version=f"Astra Dance {__version__}",help="処理はソフトウェアの版を表示します。")
    cmds=p.add_subparsers(prog=p.prog,dest="command",metavar="操作名",required=True,help=argparse.SUPPRESS)
    def cmd(name,desc,output=True,*,aliases=()):
        a=cmds.add_parser(name,description=desc,aliases=aliases)
        if output is not None:
            a.add_argument("-o","--out",metavar="PATH",type=Path,required=output,help="担当者は既存のファイルと異なる保存先を指定してください。")
        return a

    def file(a,key,text):
        a.add_argument(key,type=Path,metavar=key.upper(),help=text)
    def model(a):
        file(a,"model","担当者は .blend、.glb、.gltf、.fbx、.vrm のいずれかのファイルを指定します。")
    def motion(a):
        file(a,"motion","担当者は生成または修正した動作の JSON を指定します。")
    def blender(a,log=True):
        a.add_argument("--blender",help="担当者は必要に応じて Blender の実行ファイルを指定します。")
        if log:
            a.add_argument("--log",type=Path,help="処理は Blender の出力を新しいログに保存します。")
    def mapping(a):
        a.add_argument("--calibrate-soles",action="store_true",help="解析器はすねの影響で変形する靴の頂点とウェイトを調べ、脚の補正に使える情報をリグに追加します。")
        a.add_argument("--map",dest="mapping",type=Path,help="担当者は骨や制御先を指定する対応表の JSON を指定します。")
        a.add_argument("--armature",help="担当者は複数の骨格から対象の名前を選択します。")
    def music(a):
        a.add_argument("--bpm",type=float,help="担当者は 1 分間の拍数を指定します。")
        a.add_argument("--beats",type=int,help="担当者は手動入力の場合に全体の拍数を指定します。")
        a.add_argument("--audio",type=Path,help="担当者は使用できるローカル音源を指定します。")
        a.add_argument("--offset",type=float,help="担当者は最初の拍の秒数を指定します。")
        a.add_argument("--meter",type=int,default=4,help="担当者は 1 小節の拍数を指定します。初期値は 4 です。")
    def planning(a):
        a.add_argument("--intent",type=Path,help="担当者は区間別の足運びや独自の身振りを含む演出の JSON を指定します。")
        a.add_argument("--phrasing",choices=("staged","full","minimal"),help="計画器は staged で見せ場から全身を組み立てます。full と minimal は従来の自動計画を使います。")
        a.add_argument("--reference",type=Path,help="担当者は単独の実演の analyze-reference 結果を指定します。計画器は強弱と手足の動く時間の配分を参考にします。")
        a.add_argument("--style",choices=tuple(STYLES),default=None,help="担当者は既定の様式を選択します。演出の区間指定を優先します。")
        a.add_argument("--variation",type=int,help="計画器はこの整数に従って主な手や高さの組を変更します。初期値は 0 です。")
    def generation(a):
        a.add_argument("--dynamics", choices=("auto", "on", "off"), default="auto",
                       help="処理は全身の動きから踏み替えと跳躍の重心を調整します。auto は標準の支持と脚の高さの補正を使う staged の計画に適用します。")
        a.add_argument("--fps",type=int,default=30,help="担当者は毎秒のフレーム数を 12 から 120 で指定します。")
        a.add_argument("--support",choices=["early","late","none"],default="early",help="処理は腰を支持脚に寄せる時刻を変えます。")
        a.add_argument("--curve",choices=["phrase","linear","smooth"],default="phrase",help="処理は手の着点の間の軌道を変えます。")
        a.add_argument("--arm-filter",choices=["adaptive","shoulder","paired"],default="adaptive",help="処理は角度制限がない腕で肩と肘の回転を平滑化します。adaptive は素早い動作の前後で前腕も滑らかにします。")
        a.add_argument("--pace",choices=list(PACING),default="adaptive",help="担当者は腰と手の加減速の方式を選びます。")
        for k,title in [("face_space","腕長に対する顔と手の間隔"),("extra_hem","脚長に対する裾の余裕")]:
            a.add_argument("--"+k.replace("_","-"),type=float,default=0.,help=f"担当者は{title}を指定します。")
        for k,title in [("bounded","腕の制約計算"),("reach","腰の高さの補正"),("cloth","衣装の骨の動作"),("avoid","手の経路の補正")]:
            a.add_argument("--no-"+k,dest=k,action="store_false",help=f"処理は比較のため{title}を省きます。")
    def dimensions(a):
        a.add_argument("--width",type=int,default=720,help="担当者は横の画素数を偶数で指定します。")
        a.add_argument("--height",type=int,default=900,help="担当者は縦の画素数を偶数で指定します。")
    def frames(a,one=True):
        a.add_argument("--frames",help="担当者は開始、終了を含む範囲を 12:36 と指定します。"+("" if one else "処理は 1,4,7 や 1:25:2 も受け付けます。"))
    def studio(a):
        group=a.add_mutually_exclusive_group()
        group.add_argument("--studio",action=argparse.BooleanOptionalAction,default=None,help="処理は照明と背景を追加します。初期設定では .blend の撮影環境を保ちます。")
        group.add_argument("--stage",dest="studio",choices=("daylight","runway"),help="処理は明るい舞台 daylight または暗い舞台 runway を追加します。担当者は編集用の .blend か、EEVEE または Cycles による撮影で使用してください。")
    def speed(a):
        a.add_argument("--speed",type=float,default=1.,help="担当者は再生倍率を 0.125 から 2 で指定します。")
        a.add_argument("--crf",type=int,default=17,help="処理は動画の圧縮品質を設定します。値が小さいほど容量が増えます。")
    def engine(a,default="eevee"):
        a.add_argument("--engine",choices=["eevee","cycles","workbench","quick","source"],default=default,
                       help=f"担当者は Blender の描画方法を選びます。初期値は {default} です。quick は頂点色を持つモデルの動作確認に使う簡易描画です。")
    def rendering(a):
        a.add_argument("--samples",type=int,default=8,help="担当者は描画時の試料数を指定します。")
        engine(a)
        studio(a)
        dimensions(a)
    def camera(a):
        a.add_argument("--camera",choices=["front","three","side","back","mv","source"],help="処理は .blend の撮影カメラを設定します。mv は拍に沿って画角を変えます。")
    def stride(a,default):
        a.add_argument("--stride",type=int,default=default,help=f"処理は指定フレーム間隔で変形を検算します。初期値は {default} です。")
    def morphs(a):
        a.add_argument("--morphs",action="store_true",help="処理は GLB の表情の重みをフレームごとに保存し、出力ファイルの重みを照合します。")

    a=cmd("run","処理はモデルと拍情報から新しい作業用ディレクトリに動作、評価、プレビューを保存します。")
    model(a)
    a.add_argument("--score",type=Path,help="担当者は作成済みの拍時刻表を指定できます。動画と併せて指定した --audio は試写だけに使います。")
    a.add_argument("--preview",choices=["none","sheet","video","diagram"],default="sheet",help="担当者は試写の種類を選びます。処理は video と diagram の動画に --audio の音声も入れます。")
    a.add_argument("--export",choices=["blend","glb","fbx","none"],default="blend",help="担当者は書き出し形式を選びます。処理は作り直しが必要な動作を draft という名前で保存します。")
    morphs(a)
    a.add_argument("--audit",type=Path,help="担当者は衣装の検査用設定の JSON を指定できます。")
    a.add_argument("--track-soles",action="store_true",help="検査処理は靴底の頂点を選び、Blender 内で高さと移動量を追跡します。")
    a.add_argument("--auto-refine",action=argparse.BooleanOptionalAction,default=True,
                   help="処理は問題を部分修正し、前後を比較して採否と両案を保存します。意図した顔の近くの手は --no-auto-refine で維持できます。")
    blender(a,False)
    for op in [mapping,music,planning,generation,rendering,camera]:
        op(a)
    a=cmd("finish","処理は既存の踊りに合わせてカメラを調整し、短い試写、編集用シーンと評価結果を新しいフォルダーに保存します。")
    motion(a);model(a);blender(a,log=False);dimensions(a);morphs(a);stride(a,1);frames(a)
    a.set_defaults(width=1280,height=720)
    a.add_argument("--shot",action="append",type=int,help="担当者は 1 から数えたカット番号を指定します。複数の場合は指定を繰り返します。")
    a.add_argument("--beats",type=float,nargs=2,help="担当者は開始拍と終了拍で見せ場を指定できます。")
    a.add_argument("--keep",help="担当者は必須部位をカンマで区切ります。初期値は hands,face です。")
    a.add_argument("--margin-px",type=float,default=0.,help="担当者は画面の四辺に確保する画素数を指定します。")
    a.add_argument("--ease-seconds",type=float,default=0.,help="担当者は構図を移動する片道の秒数を指定できます。")
    a.add_argument("--requirements",type=Path,help="担当者はカットや拍と、手動で選んだ部位の条件を一つの JSON で指定できます。")
    a.add_argument("--points-only",action="store_true",help="処理は手の代表点だけで構図を計算します。")
    a.add_argument("--prepare-only",action="store_true",help="処理は物体と骨の重みを調べ、編集できる設定を保存して終了します。")
    a.add_argument("--preview",choices=["none","quick","eevee"],default="quick",help="処理は --frames の指定がないときに最大 8 秒を試写します。")
    a.add_argument("--audit",help="担当者は auto または衣装検査用の設定ファイルを指定します。auto は手、前腕、胴の候補と靴底を調べます。")
    a.add_argument("--reuse-audit",nargs=2,type=Path,metavar=("MOTION","AUDIT"),help="担当者はカメラだけを変えた場合に、元の動作とその面の検査結果を指定できます。")
    a.add_argument("--resume-dir",type=Path,help="担当者は中断後に再利用する面の検査記録の保存先を指定します。")
    a.add_argument("--progress",action="store_true",help="処理は制作の進捗を標準エラー出力に JSON で書きます。")
    a.add_argument("--glb",action="store_true",help="処理は編集用ファイルと一緒に GLB を保存します。--morphs でも出力します。")
    a.add_argument("--playback",action="store_true",help="処理は出力した GLB を新しい Blender のシーンで再生して表情を照合します。")
    a=cmd("inspect-rig","解析器は対象モデルの骨、制約、各部の対応を測定します。")
    model(a); mapping(a); blender(a)
    a=cmd("measure-legs","計測処理は Blender で左右の脚と靴の表面の代表点とウェイトを記録します。")
    model(a)
    file(a,"rig","担当者は同じモデルを inspect-rig で調べた結果の JSON を指定します。")
    blender(a,log=False)
    a=cmd("analyze-music","解析器はローカル音源または BPM と拍数から拍時刻表を作ります。")
    music(a)
    a=cmd("align-beats","処理は外部の拍列を音源の長さと照合し、指定した拍の時刻を保って拍時刻表を作ります。")
    a.add_argument("--beats",type=Path,required=True,help="担当者は外部の拍時刻と固定する拍を JSON で指定します。")
    source=a.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio",type=Path,help="担当者は手元の本番音源を指定します。")
    source.add_argument("--duration",type=float,help="担当者は音源の長さだけで比較する場合に秒数を指定します。")
    a=cmd("analyze-reference","解析器はローカルの実演映像から、指定区間の関節の速度や信頼指標を集計します。")
    file(a,"video","担当者は利用できる動画ファイルを指定します。")
    for k,n in [("start","開始"),("end","終了")]:
        a.add_argument("--"+k,required=True,type=float,help=f"担当者は{n}時刻を秒で入力します。")
    for k,name in [("detector","人物検出"),("pose","姿勢推定")]:
        a.add_argument("--"+k,required=True,type=Path,help=f"担当者は{name}用の ONNX ファイルを指定します。")
    a.add_argument("--target",required=True,type=float,nargs=2,metavar=("X","Y"),help="担当者は最初の胴の中心を画面左上からの比率で指定します。")
    a.add_argument("--sample-fps",type=int,default=24,help="処理は毎秒の分析対象枚数をこの値に近づけます。")
    a=cmd("design","計画器は新しいフォルダーに元の計画、曲の構成、編集用の design.json、関節の単位と向きを記した vocabulary.json を保存します。"
          "担当者は拍時刻表から始める場合にだけ --intent、--phrasing、--reference、--style、--variation を使えます。")
    file(a,"source","担当者は拍時刻表または既存の振り付け計画の JSON を指定します。")
    a.add_argument("--focus",type=float,nargs=2,metavar=("START","END"),
                   help="担当者は曲の先頭を 0 拍として、4～16 拍の試作区間を指定します。処理は終了拍を含めません。")
    a.add_argument("--hit",type=float,help="担当者は試作区間内で主題を見せる拍を曲の先頭から数えて指定します。")
    a.add_argument("--action",choices=tuple(ACTIONS),
                   help="担当者は演者の行動を選びます。send は合図を送り、invite は招き、open は迎え、cut はためらいを振り切る動作です。")
    a.add_argument("--side",choices=("l","r"),help="担当者は主に使う手を演者から見た左 l または右 r で指定します。")
    a.add_argument("--concept",help="担当者は曲の演出意図を設計表に記録します。")
    a.add_argument("--character",help="担当者は演者の人物像を設計表に記録します。")
    a.add_argument("--reprise",action="append",nargs=2,metavar=("BEAT","MODE"),
                   help="担当者は再演の開始拍と行動を指定できます。answer は聞き返し、insist は強い引きと再度の合図、"
                        "withdraw はためらい、mirror は反対の手での再演です。指定時は自動の再演に代わり、指定分を順に作ります。")
    a.add_argument("--study",type=Path,help="担当者は analyze-reference の出力を指定します。計画器は手を開く場面から"
                   "試写用の別案 study を作ります。担当者は複数人の映像では特に、元映像で対象人物を確認してください。")
    planning(a)
    a=cmd("rehearse","試写処理は全曲の動作を案ごとに生成し、新しいフォルダーに指定区間の個別映像、横並びの映像、判断材料になる評価結果、採否を記録する review.html と manifest.json を保存します。")
    file(a,"folder","担当者は design で作ったフォルダーを指定します。")
    file(a,"rig","担当者は inspect-rig の結果を指定します。")
    a.add_argument("--takes",nargs="+",metavar="NAME",
                   help="担当者は 2～3 個の案名を表示順に指定します。base は比較用の元の計画です。省略時は設計表の先頭 2 案を使います。")
    clips=a.add_mutually_exclusive_group()
    clips.add_argument("--scenes",action="store_true",
                       help="処理は設計表の全場面に前後半拍を加え、重なる区間をまとめて曲順に再生します。")
    clips.add_argument("--beats",type=float,nargs=2,metavar=("START","END"),action="append",
                   help="担当者は曲の先頭を 0 拍として終了拍を含まない範囲を指定します。複数回指定すると初回と再演を続けて試写できます。"
                        "省略時は試作区間の前後に最大 1 拍を加えます。")
    a.add_argument("--slow",action="store_true",help="試写処理は等速の映像に加え、半速の比較映像も作ります。")
    a.add_argument("--view",choices=("front","three","side","back","mv","source"),default="front",
                   help="担当者は視点を一つ選びます。処理はモデルの固定視点で全案の画角をそろえます。mv と source にはモデルが必要です。")
    a.add_argument("--model",type=Path,help="担当者はリグに対応するモデルを指定します。省略時は処理が骨格を描きます。")
    a.add_argument("--audio",type=Path,help="担当者は試写と同じ時刻の手元の音源を指定します。")
    engine(a,"quick")
    generation(a)
    dimensions(a)
    a.set_defaults(width=512,height=640)
    blender(a,log=False)
    a=cmd("plan-choreography","計画器は採用した案を全曲の計画に反映します。担当者は設計フォルダーを使う場合に --take、"
          "--decision、設計表の decision.chosen のいずれかで案を選びます。"
          "計画器は拍時刻表と演出から区間、手の着点、足運び、表情を直接組み立てることもできます。")
    a.add_argument("score",type=Path,metavar="SCORE_OR_FOLDER",
                   help="担当者は拍時刻表の JSON または design で作ったフォルダーを指定します。")
    adoption=a.add_mutually_exclusive_group()
    adoption.add_argument("--take",help="担当者は設計表から選んだ案名を指定します。")
    adoption.add_argument("--decision",type=Path,help="担当者は試写ページで保存した decision.json または decision.chosen に採用案名を記入した manifest.json を指定します。")
    planning(a)
    a=cmd("generate-motion","生成器は計画と対象リグの計測値から全身の動作を生成します。")
    file(a,"plan","担当者は振り付け計画の JSON を指定します。")
    file(a,"rig","担当者はリグの解析結果を指定します。")
    generation(a)
    a.add_argument("--preserve-from",type=Path,help="処理は対応表で外部担当に指定した指や補助骨の回転を、同じ骨格と時刻の動作から引き継ぎます。")
    a=cmd("retarget","生成器は同じ計画を別のリグに合わせて計算し、部分修正を再適用します。")
    motion(a);file(a,"rig","担当者は移し替え先のリグの解析結果を指定します。")
    a=cmd(SCENE_COMMANDS[0],"処理は動作をモデルに適用し、.blend、.glb または .fbx で書き出します。"
          "担当者は apply-motion と export のどちらの名前でも同じ引数を指定できます。",aliases=SCENE_COMMANDS[1:])
    motion(a);model(a);blender(a);stride(a,8);camera(a);studio(a);dimensions(a);morphs(a)
    a.add_argument("--audio",type=Path,help="処理は空のシーケンサーの先頭に手元の曲を置き、.blend に音源を格納します。")
    a.add_argument("--result",type=Path,help="処理は変形の検算結果も JSON に保存します。")
    a=cmd("verify-model","処理は Blender で動作を適用し、実測値と目標値を比較します。")
    motion(a);model(a);blender(a);stride(a,1)
    a=cmd("audit-mesh","処理は指定した物体同士の面の交差と靴底の高さを測定します。")
    motion(a);model(a);blender(a)
    a.add_argument("--resume-dir",type=Path,help="処理は専用の保存先に検査済みの区間を記録します。担当者は同じ設定と保存先で再開できます。")
    a.add_argument("--batch-size",type=int,help="担当者は再開時に再利用する区間の標本数を指定します。既定値は 240 です。")
    a.add_argument("--progress",action="store_true",help="処理は検査の進捗を標準エラー出力に 1 行ずつ JSON で書きます。")
    a.add_argument("--config",type=Path,help="担当者は照合するメッシュと靴の物体名を JSON で指定します。予備検査では isolate_parts を true にすると対象外の形状を一時的に隠します。担当者は最終確認でこの項目を外してください。")
    a.add_argument("--track-soles",action="store_true",help="検査処理は左右の靴底を自動で選び、変形を追跡します。")
    frames(a,False)
    a=cmd("evaluate","評価処理は接地、姿勢、急な変化、拍、主題、手の保持と実演との違いを調べます。")
    motion(a)
    a.add_argument("--thresholds",type=Path,help="担当者はしきい値を変更する JSON を指定します。")
    a.add_argument("--loop",action="store_true",help="処理は最後と最初のフレームの位置を比較します。")
    a.add_argument("--audit",type=Path,help="担当者は同じ動作に対する audit-mesh の結果を指定します。")
    a.add_argument("--audit-from",type=Path,help="担当者は --audit の結果を別の撮影条件で再利用するときに検査時の動作を指定してください。")
    a.add_argument("--camera-report",type=Path,help="担当者は同じ動作の check-camera の結果を指定します。")
    a.add_argument("--verification",type=Path,help="担当者は同じ動作の verify-model または適用時の検算結果を指定します。")
    a=cmd("inspect-support","処理は重心の速度変化と足の接触の情報から、踏み替えの前後に見直す区間を推定します。")
    motion(a)
    a.add_argument("--height-m",type=float,help="担当者はモデルの実寸に対応する身長をメートル単位で指定できます。")
    a.add_argument("--details",action="store_true",help="処理は各フレームの推定値を結果ファイルに追加します。")
    a=cmd("propose-support","処理は指定した拍の範囲で支持脚へ腰を移動する時刻や位置の変更を試し、再生成して評価した案を返します。")
    motion(a)
    a.add_argument("--start",type=float,required=True,help="担当者は修正を許す区間の開始拍を 0 から数えて指定します。")
    a.add_argument("--end",type=float,required=True,help="担当者は区間の終了拍を指定します。")
    a.add_argument("--height-m",type=float,help="担当者はモデルの実寸に対応する身長をメートル単位で指定できます。")
    a.add_argument("--limit",type=int,default=3,help="担当者は返す候補の上限を 1 から 3 で指定します。")
    a=cmd("apply-support","処理は propose-support で選んだ案を元の動作に適用して新しい動作を保存します。")
    motion(a)
    file(a,"proposal","担当者は元の動作に対して propose-support で作った提案を指定します。")
    a.add_argument("--candidate",type=int,default=1,help="担当者は適用する案の番号を 1 から数えて指定します。")
    a=cmd("audit-legs","処理は Blender で指定したモデルを動かし、左右の脚と靴の表面が交差するフレームを検査します。")
    motion(a); model(a); frames(a,False); blender(a,log=False)
    a=cmd("inspect-legs","処理は左右の脚と靴が互いに重なる可能性がある区間を三次元の距離から推定します。")
    motion(a)
    a.add_argument("--dimensions",type=Path,help="担当者は必要に応じて measure-legs の結果を指定します。")
    depth=a.add_mutually_exclusive_group()
    depth.add_argument("--limit",type=int,default=8,help="担当者は確認する区間の数を指定します。既定値は 8 件です。")
    depth.add_argument("--all",action="store_true",help="処理は検出した全区間を出力します。")
    for name,description in (
        ("study-shape","処理は正面での全身の広がり、左右の差、腕と脚の使い分け、静止と加速の候補時刻を測定します。"),
        ("study-music","処理は身体の動きが音や拍より先行する時間と遅れる時間を、計画した時刻と分けて調べます。"),
    ):
        a=cmd(name,description,False)
        motion(a)
        a.add_argument("--start",type=float,default=0.,help="担当者は調べる区間の開始拍を 0 起点で指定します。")
        a.add_argument("--end",type=float,help="担当者は調べる区間の次の開始拍を指定します。省略時は曲の末尾まで調べます。")
        if name=="study-music":
            a.add_argument("--audio",type=Path,help="担当者は使用できるローカル音源を曲頭から指定します。処理は音源を省略すると拍情報を使います。")
            a.add_argument("--limit",type=int,default=8,help="担当者は表示する観測数の上限を指定します。")
    a=cmd("diagnose","処理は評価結果から該当区間と修正案を絞り込みます。",False)
    file(a,"report","担当者は evaluate または check-camera の JSON を指定します。")
    a.add_argument("--code",help="担当者は問題の種類を指定します。")
    a.add_argument("--level",choices=["review","error"],help="担当者は確認の要否を指定します。")
    a.add_argument("--limit",type=int,default=6,help="担当者は表示する件数の上限を指定します。")
    frames(a)
    a=cmd("refine","修正処理は選択した区間に補正を加え、新しい動作を保存します。")
    motion(a);frames(a)
    a.add_argument("--fix",choices=FIXES,default="auto",help="担当者は修正の種類を選びます。")
    a.add_argument("--report",type=Path,help="担当者は自動修正の根拠とする評価の JSON を指定します。")
    a.add_argument("--problem",type=int,help="担当者は diagnose の problem 番号で --report の修正対象を一件に限定できます。")
    a.add_argument("--from-surface",action="store_true",help="処理は --fix hand-path と --report で、手と胴の面から方向と移動量を見積もります。")
    a.add_argument("--protect",type=Path,help="担当者は保護する手と拍またはモチーフを指定します。処理は補正案を採用できない場合に原案を保存します。")
    a.add_argument("--fade",type=int,help="担当者は補正を徐々に変えるフレーム数を指定します。")
    a.add_argument("--margin",type=float,default=.058,help="担当者は衣装の追加の余裕を脚長に対する比率で設定します。")
    a.add_argument("--joint",help="担当者は編集対象の骨の名前か役割を指定します。")
    a.add_argument("--degrees",type=float,nargs="+",metavar="DEG",help="担当者は肘の修正に角度を一つ、局所回転に三軸の角度を度で指定します。")
    a.add_argument("--forearm-share",type=float,help="担当者は肘の修正で手の向きを保つため、前腕が受け持つひねりの割合を 0 から 1 で指定します。")
    a.add_argument("--offset-cm",type=float,nargs=3,metavar=("OUT","FORWARD","UP"),help="担当者は --fix hand-path で l_hand または r_hand を外、前、上へ動かす距離を cm で指定します。")
    a=cmd("compare","比較処理は動作または評価結果の測定値と条件の差を調べます。",False)
    file(a,"before","担当者は変更前の動作か評価を指定します。")
    file(a,"after","担当者は変更後の動作か評価を指定します。")
    a=cmd("check-camera","処理は撮影計画を使って、手足の見切れと顔への重なりを検査します。",False)
    motion(a);dimensions(a);blender(a)
    a.add_argument("--requirements",type=Path,help="担当者はカットまたは拍ごとに、画面に収める部位と必要な余白を JSON で指定します。")
    a.add_argument("--model",type=Path,help="担当者は regions に指定した頂点を測る場合に元のモデルを指定します。")
    a.add_argument("--motion-out",type=Path,help="処理は画角の変更案を適用した動作を別に保存します。検査結果は補正前の画角を示します。")
    a=cmd("design-shots","撮影計画器は視線、腕と脚の見え方、動作の区切りを考慮して撮影方向と切り替えを提案します。")
    motion(a)
    dimensions(a)
    source=a.add_mutually_exclusive_group()
    source.add_argument("--brief",type=Path,help="担当者は強調したい部分と切り替えの頻度を JSON で指定します。")
    source.add_argument("--proposal",type=Path,help="処理は前の提案で編集した shots を、提案に保存した画面の寸法で再評価します。")
    a.add_argument("--motion-out",type=Path,help="処理は身体の動きを保ち、撮影計画を適用した新しい動作も保存します。")
    a=cmd("fit-camera","処理は複数の動作を同じ身長比と画角で比較する固定カメラの設定を作成します。")
    a.add_argument("motions",type=Path,nargs="+",help="担当者は比較する動作の JSON を指定してください。")
    a.add_argument("--view",choices=["front","three","side","back"],default="front",help="担当者は全員を撮影する方向を一つ指定してください。")
    a.add_argument("--margin",type=float,default=.04,help="担当者は身長比で画面端の余白を指定できます。")
    dimensions(a)
    a=cmd("render-preview","処理は動作の図またはモデルを、静止画の一覧か動画で保存します。")
    motion(a);blender(a);rendering(a);frames(a,False);speed(a)
    a.set_defaults(width=None,height=None)
    a.add_argument("--model",type=Path,help="担当者がモデルを省くと、処理は関節や接地の確認図を描きます。")
    a.add_argument("--views",help="担当者は front、side、three、back、mv、source から視点を選び、コンマで区切ります。画角の報告とモデルを渡すと処理は mv を使います。")
    a.add_argument("--problems",type=Path,help="処理は evaluate または check-camera の結果から、確認すべき画像か動画を抜き出します。")
    a.add_argument("--problem",type=int,help="担当者は動画で見る指摘を、元の issues の先頭を 1 とする番号で指定します。")
    a.add_argument("--highlights",nargs="?",const="all",metavar="KINDS",help="処理は見せ場を選びます。担当者は jump,spin,hold,expression の一部に絞れます。")
    a.add_argument("--reprise",nargs="*",type=float,metavar="BEAT",help="処理は初回と再演を拍に合わせて左右に並べます。担当者は初回の開始拍、再演の開始拍、比較する拍数を指定します。数値を省くと処理は拍時刻表の反復候補を使います。音声は初回に合わせます。")
    a.add_argument("--audio",type=Path,help="処理は手元の音源から試写と同じ区間だけを切り出し、再生速度を合わせます。")
    a.add_argument("--padding",type=float,help="担当者は指摘または見せ場の前後に追加する秒数を指定します。初期値は 0.5 秒です。")
    a.add_argument("--cache",type=Path,help="担当者は同じ条件の再実行で画像を再利用するために保存場所を指定します。")
    a.add_argument("--count",type=int,default=12,help="担当者は一覧画像の時刻数または見せ場の最大件数を指定します。")
    a.add_argument("--cols",type=int,default=4,help="担当者は一覧画像の列数を指定します。")
    a.add_argument("--trail",type=float,default=.35,help="確認図は直前の指定秒数の軌跡を表示します。")
    a.add_argument("--framing",type=Path,help="担当者は fit-camera の設定を指定できます。処理は --views を省くと保存した方向を、--width と --height を両方省くと保存した解像度を使います。")
    a=cmd("verify-glb","処理は保存した GLB を新しいシーンで再生し、各表情の重みをファイルと照合します。")
    file(a,"model","担当者は Astra Dance から書き出した GLB を指定します。")
    blender(a);frames(a,False)
    a.add_argument("--result",type=Path,required=True,help="担当者は書き出し時の --result の JSON を指定します。")
    a.add_argument("--pair",nargs=2,metavar=("A","B"),help="担当者は同時使用を数える制御元を二組指定します。各組の名前はカンマで区切ります。")
    a.add_argument("--active-above",type=float,help="処理は各組で一つ以上の重みが指定値を超えたフレームを数えます。")
    a=cmd("compare-preview","処理は長さと速度をそろえた 2 本から 4 本の動画を横に並べます。")
    a.add_argument("videos",type=Path,nargs="+",help="担当者はローカルの動画を表示順に指定します。")
    a.add_argument("--label",action="append",help="担当者は各列にこの引数を一度ずつ指定します。")
    a.add_argument("--audio",type=Path,help="担当者は各列の先頭に合わせた音源か音声付きの試写を 1 本指定できます。")
    speed(a)
    a=cmd("schema","処理は指定された JSON の仕様を返します。",False)
    a.add_argument("kind",choices=KINDS,help="担当者は出力する仕様の名前を指定します。")
    a=cmd("validate","処理は JSON の形式と処理ごとの条件を検査します。",None)
    file(a,"path","担当者は検査する JSON を指定します。")
    a.add_argument("--kind",choices=KINDS,help="担当者は形式名のない入力について検査する仕様を指定します。")
    p.epilog=operation_guide(cmds.choices)
    return p

def _object(path,kind=None):
    if path is None:
        return None
    data=read(path)
    if not isinstance(data,dict):
        raise ValueError(f"担当者は {path} に JSON オブジェクトを保存してください。")
    if kind:
        validate(data,kind,deep=False)
    return data


def _score(a):
    from .music import make_score,analyze_music
    if getattr(a,"score",None):
        if any(x is not None for x in (a.beats,a.bpm,a.offset)):
            raise ValueError("担当者は既存の拍時刻表を使うとき、拍数やテンポと開始時刻の指定を省いてください。")
        if a.audio and getattr(a,"preview",None) not in ("video","diagram"):
            raise ValueError("担当者は拍時刻表と音源の両方を使う場合、--preview video または diagram で音声付き動画を作成してください。")
        return _object(a.score,"score")
    if a.audio:
        if a.beats is not None:
            raise ValueError("担当者は音源から拍を抽出する場合に --beats を省いてください。")
        return analyze_music(a.audio,bpm=a.bpm,offset=a.offset,meter=a.meter)
    if a.bpm is None or a.beats is None:
        raise ValueError("担当者は音源がある場合に --audio を指定し、拍を手動で作る場合に --bpm と --beats を指定してください。")
    return make_score(a.bpm,a.beats,offset=a.offset if a.offset is not None else 0.,meter=a.meter)


def _plan(a,score):
    from .plan import plan_choreography
    intent=_object(a.intent,"intent") or {}
    if a.phrasing:
        intent["phrasing"]=a.phrasing
    if a.reference:
        from .staging import reference_direction
        measured=reference_direction(_object(a.reference))
        intent["direction"]={**measured,**intent.get("direction",{})}
    if a.style:
        intent["style"]=a.style
    return plan_choreography(score,intent,variation=a.variation if a.variation is not None else 0)


def _use_existing_plan(a):
    keys = ("intent", "phrasing", "reference", "style", "variation")
    overrides = ["--" + key for key in keys if getattr(a, key) is not None]
    if overrides:
        raise ValueError(
            f"担当者は既存の計画を使う場合、{'、'.join(overrides)} を省いてください。"
            "初稿の条件を変更する場合は、拍時刻表を指定して design を実行してください。"
        )


def _design(a):
    from .composition import start_session
    data = _object(a.source)
    if data.get("schema") == "astra.plan/1":
        _use_existing_plan(a)
        validate(data, "plan", deep=False)
        plan = data
    elif data.get("schema") == "astra.score/1":
        validate(data, "score", deep=False)
        plan = _plan(a, data)
    else:
        raise ValueError("担当者は design に拍時刻表か既存の振り付け計画の JSON を指定してください。")
    return start_session(a.out, plan, focus=a.focus, hit=a.hit, action=a.action, side=a.side,
                         concept=a.concept, character=a.character, study=_object(a.study), reprises=a.reprise)


def _generation_settings(a):
    keys = ("fps", "support", "curve", "pace", "arm_filter", "bounded", "reach", "cloth",
            "avoid", "face_space", "extra_hem", "dynamics")
    return {k: getattr(a, k) for k in keys}


def _rehearse(a):
    from .composition import compile_design, load_session
    from .rehearsal import rehearse
    base, design = load_session(a.folder)
    choices = design["takes"]
    names = a.takes if a.takes is not None else list(choices)[:2]
    if a.takes is None and len(names) == 1:
        names.insert(0, "base")
    if not 2 <= len(names) <= 3 or len(set(names)) != len(names):
        raise ValueError("担当者は --takes に異なる案名を 2～3 個、表示したい順で指定してください。")
    if any(name != "base" and name not in choices for name in names):
        raise ValueError(f"担当者は --takes に元の計画を示す base または設計表の {list(choices)} から選んだ案名を指定してください。")
    beats = a.beats
    if a.scenes:
        from .rehearsal import scene_windows
        beats = scene_windows(design, len(base["score"]["times"]) - 1)
    if beats is None:
        start, end = design["focus"]
        beats = [max(0, start - 1), min(len(base["score"]["times"]) - 1, end + 1)]
    preserved = {name: [] for name in names}
    plans = {name: compile_design(base, design, take=name, preserved=preserved[name]) for name in names}
    return rehearse(plans, _object(a.rig, "rig"), a.out, beats=beats, model=a.model, audio=a.audio,
                    width=a.width, height=a.height, blender=a.blender, settings=_generation_settings(a),
                    view=a.view, engine=a.engine, slow=a.slow, preserved=preserved)


def _generate(a,plan,rig):
    from .motion import generate_motion
    return generate_motion(plan,rig,preserve=_object(getattr(a,"preserve_from",None),"motion"),**_generation_settings(a))


def _save(a,result,brief=None):
    if getattr(a,"out",None):
        write(a.out,result,pretty=result.get("schema")!="astra.motion/1")
        return dict(out=str(a.out),**(brief or {}))
    return result


def _inspect(a):
    from .rig import inspect_rig
    return inspect_rig(a.model,mapping=_object(a.mapping,"override"),armature=a.armature,blender=a.blender,log=getattr(a,'log',None),calibrate_soles=a.calibrate_soles)


def _rig_info(r):
    return dict(ready=r['ready'],bones=len(r['bones']),mapped=len(r['roles']),
                  height=r['height'],armature=r["armature"],issues=r["issues"][:6],
                  channels=r.get("channel_info",{}).get("summary",{}),
                  sole_profile={s:value["status"] for s,value in r.get("sole_profile",{}).items()})


def _m_info(m):
    info=dict(frames=m['frames'],fps=m['fps'],seconds=round(m['frames']/m['fps'],5),plan_id=m["plan_id"],
              changes=len(m.get("changes",[])))
    if "external" in m:
        info["external"]={**m["external"],"missing":len(m["external"]["missing"])}
    return info


def _scene_info(result):
    v=result.get('verification',{})
    info=dict(out=result["output"],blender=result["blender"],frames=result["frames"],
              max_error=v.get("max_error"),channels=result.get("channels",0))
    for key in ("audio","design"):
        if key in result:
            info[key]=result[key]
    if "external" in result:
        info["external"]={**result["external"],"missing":len(result["external"]["missing"])}
    if result.get("shape_conflicts"):
        info["shape_conflicts"]=result["shape_conflicts"]
    if v:
        info["max_error_mm"]=v.get("max_error_mm")
        info["verification_samples"]=v.get("samples")
    if "morphs" in result:
        info["morphs"]={k:result["morphs"][k] for k in ("status","matched","omitted_or_unverified",
                         "missing_sources","max_abs_error","negative_targets","warnings") if k in result["morphs"]}
    return info


def _one_run(a):
    if a.morphs and a.export!="glb":
        raise ValueError("担当者は --morphs と --export glb を一緒に指定してください。")
    from .production import apply_motion,audit_mesh,render_preview
    from .camera import check_camera
    from .quality import evaluate
    from .coverage import brief,coverage
    root=a.out.absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"作業場所 {root} は既に存在します。担当者は新規の出力先を指定するか、保存済みの中間ファイルから各コマンドを実行してください。")
    score=_score(a)
    plan=_plan(a,score)
    config=_object(a.audit,"mesh_audit")
    if a.track_soles:
        config={**(config or {}),"track_soles":True}
    if a.camera=="source" and a.model.suffix.lower()!=".blend":
        raise ValueError("担当者は撮影用のカメラを含む .blend に対して source を指定してください。")
    rig=_inspect(a)
    root.mkdir(parents=True)
    result=dict(out=str(root),files={})
    def save(kind,data):
        dest=root/(kind+".json")
        write(dest,data,pretty=data.get("schema")!="astra.motion/1")
        result["files"][kind]=dest.name
        return dest
    save("rig",rig)
    if not rig["ready"]:
        return dict(**result,**_rig_info(rig))
    save("score",score)
    save("plan",plan)
    if (score.get("analysis") or {}).get("phrase_returns"):
        result["phrase_returns"]=score["analysis"]["phrase_returns"][:1]
    m=_generate(a,plan,rig)
    def measure(motion):
        return audit_mesh(a.model,motion,config,blender=a.blender)
    audit=measure(m) if config else None
    report=evaluate(m,audit=audit)
    if a.auto_refine:
        from .review import candidate
        trial=candidate(m,report,measure if config else None)
        if trial:
            next_m,next_report,next_audit,comparison=trial
            result["refinement"]=dict(accepted=comparison["accepted"],before=report["summary"],reasons=comparison["reasons"])
            save("comparison",comparison)
            if comparison["accepted"]:
                other,other_report,other_audit,prefix=m,report,audit,"before"
                m,report,audit=next_m,next_report,next_audit
            else:
                other,other_report,other_audit,prefix=next_m,next_report,next_audit,"rejected"
            save(prefix+".motion",other)
            save(prefix+".report",other_report)
            if other_audit:
                save(prefix+".audit",other_audit)
    path=save("motion",m)
    result.update(_m_info(m))
    if audit:
        save("audit",audit)
    result["summary"]=report['summary']
    result["selection"]=report["selection"]
    framing=application=None
    view=a.camera or "front"
    if view=="mv":
        framing=check_camera(m,a.width,a.height)
        save("camera",framing)
        result["camera_reviews"]=len(framing["issues"])
    scene=a.model.suffix.lower()!=".blend" if a.studio is None else a.studio
    if a.export!="none":
        opts=dict(studio=scene,camera=view,width=a.width,height=a.height) if a.export=="blend" else {}
        # 処理は自動採用を見送った候補も、担当者が Blender で直せるように保管します。
        name="draft" if report["selection"]["status"]=="revise" else "dance"
        dest=root/(name+"."+a.export)
        application=apply_motion(a.model,path,dest,blender=a.blender,morphs=a.morphs,**opts)
        if application.get("shape_conflicts"):
            result["shape_conflicts"]=application["shape_conflicts"]
        if "morphs" in application:
            result["morphs"]=_scene_info(application)["morphs"]
        save("verification",application)
        result["files"]["animation"]=dest.name
    report["coverage"]=coverage(m,audit=audit,camera=framing,verification=application,evaluated=True)
    save("report",report)
    result["coverage"]=brief(report["coverage"])
    if a.preview!="none":
        dest=root/("preview.png" if a.preview=="sheet" else "preview.mp4")
        opts={} if a.preview=="diagram" else dict(model=a.model,views=[view],engine=a.engine,studio=scene,
                                                  samples=a.samples,cache=root/"images")
        if a.audio and dest.suffix==".mp4":
            opts["audio"]=a.audio
        render_preview(path,dest,width=a.width,height=a.height,blender=a.blender,**opts)
        result["files"]["preview"]=dest.name
    return result


def dispatch(a):
    from . import production,quality
    c=a.command
    if c=="run":
        return _one_run(a)
    if c=="finish":
        from .delivery import finish
        m=_object(a.motion,"motion")
        def progress(row):
            print(encode(dict(event="finish",**row)),file=sys.stderr,flush=True)
        result=finish(m,a.model,a.out,shots=a.shot,beats=a.beats,keep=a.keep.split(",") if a.keep else None,
                      margin_px=a.margin_px,ease_seconds=a.ease_seconds,requirements=_object(a.requirements,"framing"),
                      audit="auto" if a.audit=="auto" else _object(a.audit,"mesh_audit"),
                      prior_audit=(_object(a.reuse_audit[0],"motion"),_object(a.reuse_audit[1])) if a.reuse_audit else None,
                      points_only=a.points_only,prepare_only=a.prepare_only,width=a.width,height=a.height,
                      preview=a.preview,frames=_range(a.frames,m["frames"],single=True),stride=a.stride,
                      glb=a.glb,morphs=a.morphs,playback=a.playback,resume_dir=a.resume_dir,
                      progress=progress if a.progress else None,blender=a.blender)
        if result["status"].startswith("needs_"):
            result["ready"]=False
        return result
    if getattr(a,"out",None):
        available(a.out)
    if getattr(a,"log",None) and a.out and a.log.resolve()==a.out.resolve():
        raise ValueError("担当者はログと出力に異なる保存先を指定してください。")
    if c=="schema":
        return _save(a,schema(a.kind))
    if c=="validate":
        return dict(valid=True,kind=validate(read(a.path),a.kind))
    if c=="inspect-rig":
        r=_inspect(a)
        return _save(a,r,_rig_info(r))
    if c=="measure-legs":
        from .leg_space import leg_dimensions
        result=leg_dimensions(a.model,_object(a.rig,"rig"),blender=a.blender)
        return _save(a,result,dict(schema=result["schema"],rig_id=result["rig_id"]))
    if c=="align-beats":
        from .beat_alignment import align_beats,alignment_summary
        s=align_beats(read(a.beats),audio=a.audio,duration=a.duration)
        return _save(a,s,alignment_summary(s))
    if c=="analyze-music":
        s=_score(a)
        analysis=dict(s.get("analysis") or {})
        for k in ("subbeat_accents","reentries"):
            if k in analysis:
                analysis[k+"_count"]=len(analysis.pop(k))
        return _save(a,s,dict(beats=len(s["times"])-1,sections=len(s['sections']),analysis=analysis))
    if c=="analyze-reference":
        from .reference import load_estimator,analyze
        path=a.video.resolve(strict=True)
        if path.suffix.lower() not in (".mp4",".mkv",".mov",".webm",".avi",".m4v"):
            raise ValueError("担当者はローカル動画の形式を mp4、mkv、mov、webm、avi、m4v から選択してください。")
        est=load_estimator(a.detector,a.pose)
        result=analyze(path,a.start,a.end,a.target,est,sample_fps=a.sample_fps)
        return _save(a,result,dict(samples=result["samples"],fps=result["fps"],camera=result["camera"],
                                  expansion=result["expansion"],limits=result["limits"]))
    if c=="design":
        return _design(a)
    if c=="rehearse":
        return _rehearse(a)
    if c=="plan-choreography":
        preserved=[]
        if a.score.is_dir():
            from .composition import choose
            _use_existing_plan(a)
            p=choose(a.score,take=a.take,manifest=a.decision,preserved=preserved)
        else:
            if a.take is not None or a.decision is not None:
                raise ValueError("担当者は --take か --decision を使用する場合、design が作ったフォルダーを指定してください。")
            p=_plan(a,_object(a.score,"score"))
        brief=dict(phrases=len(p['phrases']),hands=len(p['hands']),shots=len(p.get("shots",[])))
        if "composition" in p:
            from .composition import pending_changes
            if preserved:
                brief.update(preserved=len(preserved),unchanged=preserved[:3])
            skipped=pending_changes(p)
            brief.update(take=p["composition"]["take"],skipped=len(skipped),review=skipped[:3])
        if p.get("phrasing")=="staged":
            brief.update(phrasing="staged",direction=p["direction"],footprints=len(p.get("footprints",[])),
                         highlights=[h["beat"] for h in p["hands"] if h.get("accent")][:12])
            if "auto_cues" in p:
                brief.update(auto_cues=p["auto_cues"][:12],auto_cue_count=len(p["auto_cues"]))
        return _save(a,p,brief)
    if c=="generate-motion":
        m=_generate(a,_object(a.plan,"plan"),_object(a.rig,"rig"))
        return _save(a,m,_m_info(m))
    if c=="verify-glb":
        exported=_object(a.result)
        result=production.verify_glb(a.model,exported,frames=_range(a.frames,exported.get("frames",0)),
                                     pair=a.pair,active_above=a.active_above,blender=a.blender,log=a.log)
        return _save(a,result,{k:result[k] for k in ("status","export_status","samples","comparisons",
                            "max_abs_error","max_interpolated_error","simultaneous","bones","meshes",
                            "negative_targets","warnings") if k in result})
    if c=="fit-camera":
        from .camera import fit_camera
        frame=fit_camera((_object(path,"motion") for path in a.motions),a.width,a.height,view=a.view,margin=a.margin)
        return _save(a,frame,frame)
    if c=="compare-preview":
        from .video import combine_videos
        return combine_videos(a.videos,a.out,labels=a.label,speed=a.speed,crf=a.crf,audio=a.audio)
    if c=="diagnose":
        r=_review_input(a.report)
        n=r["shots"][-1]["frames"][1] if r["schema"]=="astra.camera/1" else r["frames"]
        out=quality.diagnose(r,code=a.code,level=a.level,frames=_range(a.frames,n,single=True),limit=a.limit)
        return _save(a,out,dict(total=out['total'],remaining=out['remaining']))
    if c=="compare":
        result=quality.compare(_object(a.before),_object(a.after))
        brief={k:v for k,v in result.items() if k not in ("schema","change")}
        brief["intersections"]=quality.brief_intersections(result["intersections"])
        if "recheck" in brief:
            brief["recheck"]=quality.brief_recheck(brief["recheck"])
        return _save(a,result,brief)
    m=_object(a.motion,"motion")
    if c=="design-shots":
        from .shot_design import design_shots,reassess_shots,apply_shots
        if a.motion_out:
            if a.motion_out.resolve()==a.out.resolve():
                raise ValueError("担当者は撮影計画と適用後の動作に異なる保存先を指定してください。")
            available(a.motion_out)
        if a.proposal:
            result=reassess_shots(m,_object(a.proposal))
        else:
            result=design_shots(m,a.width,a.height,brief=_object(a.brief))
        info={k:result.get(k) for k in ("before","after","warnings","width","height")}
        if a.motion_out:
            edited=apply_shots(m,result)
            write(a.motion_out,edited,pretty=False)
            info["motion_out"]=str(a.motion_out)
        return _save(a,result,info)
    if c=="study-music":
        from .musicality import musicality
        result=musicality(m,a.audio,start=a.start,end=a.end,limit=a.limit)
        return _save(a,result,{k:result[k] for k in ("beats","frames","source","counts","checks")})
    if c=="study-shape":
        from .shape_study import shape_study
        result=shape_study(m,start=a.start,end=a.end)
        return _save(a,result,{k:result[k] for k in ("beats","frames","still","fast")})
    if c=="check-camera":
        from .camera import check_camera
        from .framing import adjust_camera
        if a.motion_out:
            available(a.motion_out)
            if any(p and a.motion_out.resolve()==p.resolve() for p in (a.out,a.log)):
                raise ValueError("担当者は修正した動作、検査報告とログに異なるファイル名を指定してください。")
        result=check_camera(m,a.width,a.height,requirements=_object(a.requirements,"framing"),
                            model=a.model,blender=a.blender,log=a.log)
        info=dict(shots=len(result["shots"]),issues=len(result["issues"]),mesh=result["mesh"]["status"],
                  adjustments=len(result["adjustments"]))
        if a.motion_out:
            if any(row.get("frame_adjust") is None for row in result["adjustments"]):
                info["reason"]="処理は必要な部位の一部を測れなかったか、画角を補正できなかったため、動作を保存しませんでした。担当者は adjustments を確認してください。"
                result["reason"]=info["reason"]
            else:
                write(a.motion_out,adjust_camera(m,result),pretty=False)
                info["motion_out"]=str(a.motion_out)
                if not a.out:
                    result["motion_out"]=str(a.motion_out)
        return _save(a,result,info)
    if c=="evaluate":
        from .coverage import brief
        r=quality.evaluate(m,thresholds=_object(a.thresholds),loop=a.loop,audit=_object(a.audit),
                           audit_from=_object(a.audit_from,"motion"),
                           camera=_object(a.camera_report,"camera"),verification=_object(a.verification))
        return _save(a,r,dict(**r['summary'],motion_id=r['motion_id'],selection=r["selection"],coverage=brief(r["coverage"])))
    if c=="inspect-legs":
        from .leg_space import leg_space
        result=leg_space(m,limit=None if a.all else a.limit,dimensions=_object(a.dimensions))
        return _save(a,result,result["summary"])
    if c=="inspect-support":
        from .dynamic_support import inspect_support
        result=inspect_support(m,height_m=a.height_m,details=a.details)
        return _save(a,result,result["summary"])
    if c=="propose-support":
        from .support_edit import propose_support
        result=propose_support(m,start_beat=a.start,end_beat=a.end,height_m=a.height_m,limit=a.limit)
        brief={k:result[k] for k in ("range_frames","trials","rejected","warnings")}
        brief["before_lower_peak_legs"]=result["before"]["lower_peak_legs"]
        brief["after_lower_peak_legs"]=[q["after"]["lower_peak_legs"] for q in result["candidates"]]
        brief["candidates"]=len(result["candidates"])
        return _save(a,result,brief)
    if c=="apply-support":
        from .support_edit import apply_support
        result=apply_support(m,_object(a.proposal),candidate=a.candidate)
        return _save(a,result,_m_info(result))
    if c=="audit-legs":
        from .leg_space import audit_legs
        result=audit_legs(a.model,m,frames=_range(a.frames,m["frames"]),blender=a.blender)
        return _save(a,result,result["summary"])
    if c=="retarget":
        from .motion import retarget
        out=retarget(m,_object(a.rig,"rig"))
        return _save(a,out,_m_info(out))
    if c=="refine":
        from .refine import refine,refine_protected
        from .protection import increased_counts
        if a.report and a.fix not in ("auto","hand-path"):
            raise ValueError("担当者は --report を --fix auto または --fix hand-path と一緒に指定してください。")
        params=dict(fix=a.fix,report=_object(a.report,"report"),frames=_range(a.frames,m["frames"],single=True),
                    fade=a.fade,joint=a.joint,degrees=a.degrees,margin=a.margin,offset_cm=a.offset_cm,
                    problem=a.problem,from_surface=a.from_surface)
        if a.forearm_share is not None:
            if a.fix!="elbow":
                raise ValueError("担当者は --forearm-share を --fix elbow と一緒に指定してください。")
            params["forearm_share"]=a.forearm_share
        if a.protect:
            out,decision=refine_protected(m,protection=_object(a.protect,"protection"),**params)
            detail=dict(decision=decision)
        else:
            before=None
            if a.fix=="auto" and a.report is None and a.problem is None:
                before=quality.evaluate(m)
                params["report"]=before
            out=refine(m,**params)
            report=params["report"] or {}
            check=dict(thresholds=report.get("thresholds"),loop="loop_max_legs" in report.get("metrics",{}))
            if before is None:
                before=quality.evaluate(m,**check)
            after=quality.evaluate(out,**check)
            detail=dict(increased=increased_counts(before,after),scope="motion")
        if a.fix=="hand-path":
            detail.update(scope="motion",next="担当者は同じ検査設定で audit-mesh と check-camera を再実行し、手と胴の交差と手の余白を確認してください。")
        if a.problem is not None:
            detail["problem"]=a.problem
        ops=out.get("changes",[])[len(m.get("changes",[])):]
        display=[]
        for op in ops[:4]:
            entry=dict(op)
            if len(op["windows"])>6:
                entry.update(windows=op["windows"][:6],window_count=len(op["windows"]))
                if "offsets_cm" in entry:
                    entry["offsets_cm"]=entry["offsets_cm"][:6]
            if "protection" in op:
                entry["protected_rules"]=len(entry.pop("protection")["rules"])
            display.append(entry)
        return _save(a,out,dict(**_m_info(out),applied=display,new_changes=len(ops),**detail))
    opts=dict(blender=a.blender,log=a.log)
    if c in SCENE_COMMANDS:
        if a.result:
            available(a.result)
            if a.result.resolve() in [p.resolve() for p in (a.log,a.out) if p is not None]:
                raise ValueError("担当者は動作ファイルとログから独立した検算結果の保存先を指定してください。")
        stage=a.studio if a.studio is not None else (a.out.suffix.lower()=='.blend' and a.model.suffix.lower()!='.blend')
        camera=a.camera or ("front" if stage else None)
        result=production.apply_motion(a.model,a.motion,a.out,stride=a.stride,studio=stage,camera=camera,
                                        width=a.width,height=a.height,morphs=a.morphs,audio=a.audio,**opts)
        if a.result:
            write(a.result,result)
        return _scene_info(result)
    if c=="verify-model":
        from .coverage import brief as summarize
        result=production.verify_model(a.model,a.motion,stride=a.stride,**opts)
        v=result["verification"]
        info=dict(max_error=v["max_error"],max_error_mm=v.get("max_error_mm"),
                  samples=v["samples"],soles=v["soles"],coverage=summarize(result["coverage"]))
        if result.get("shape_conflicts"):
            info["shape_conflicts"]=result["shape_conflicts"]
        return _save(a,result,info)
    frames=_range(a.frames,m["frames"])
    if c=="audit-mesh":
        config=_object(a.config,"mesh_audit") or {}
        if a.track_soles:
            config["track_soles"]=True
        if not config:
            raise ValueError("担当者は --track-soles または --config で検査する物体を指定してください。")
        if a.resume_dir is not None and any(x is not None and x.resolve().is_relative_to(a.resume_dir.resolve()) for x in (a.out,a.log)):
            raise ValueError("担当者は検査結果とログを --resume-dir の外へ保存してください。")
        def progress(row):
            print(encode(dict(event="audit-mesh",**row)),file=sys.stderr,flush=True)
        result=production.audit_mesh(a.model,a.motion,config,frames=frames,resume_dir=a.resume_dir,
                     batch_size=a.batch_size,progress=progress if a.progress else None,**opts)
        mesh=result["mesh"]
        brief=dict(samples=mesh["samples"],intersections=[dict(pair=x["pair"],count=len(x["frames"]),
                   status=x.get("status","tested"),samples=x.get("samples",mesh["samples"])) for x in mesh["intersections"]])
        for entry,hit in zip(brief["intersections"],mesh["intersections"]):
            if "by_material" in hit:
                entry["frames_by_material"]={name:len(data["frames"]) for name,data in hit["by_material"].items()}
            if "contact_view" in hit:
                from collections import Counter
                entry["camera_frames"]=dict(Counter(row["status"] for row in hit["contact_view"]))
        if mesh.get("contact_camera"):
            brief["contact_camera"]=mesh["contact_camera"]
        if mesh.get("warnings"):
            brief.update(warnings=mesh["warnings"],isolated_meshes=mesh.get("isolated_meshes",0))
        if result.get("coverage"):
            from .coverage import brief as summarize
            brief["coverage"]=summarize(result["coverage"])
        for key in ("soles","tracked_soles"):
            if key in mesh:
                brief[key]={side:{k:v for k,v in item.items() if k not in ("trace","reasons","objects","min_vertex","contact_vertex","drift_vertex")} for side,item in mesh[key].items()}
        return _save(a,result,brief)
    if c=="render-preview":
        clip=a.out.suffix.lower()==".mp4"
        if a.reprise is not None:
            if a.problems or a.frames or a.highlights is not None:
                raise ValueError("担当者は --reprise と --problems、--frames、--highlights を別々の試写で指定してください。")
            opts.update(reprise=a.reprise)
        if a.highlights is not None and a.problems:
            raise ValueError("担当者は --highlights と --problems のどちらかを選んでください。")
        if a.problem is not None and not (a.problems and clip):
            raise ValueError("担当者は --problem を --problems と MP4 出力に組み合わせてください。")
        if a.padding is not None and not (clip and (a.problems or a.highlights)):
            raise ValueError("担当者は --padding を --problems か --highlights と MP4 出力に組み合わせてください。")
        if a.highlights is not None:
            opts.update(highlights=[] if a.highlights=="all" else [v.strip() for v in a.highlights.split(",")],
                        padding=.5 if a.padding is None else a.padding)
        if a.audio:
            opts.update(audio=a.audio)
        if a.problems:
            if frames or a.out.suffix.lower() not in (".png",".mp4"):
                raise ValueError("担当者は --problems を使うときに --frames を省き、出力に PNG または MP4 を指定してください。")
            r=_review_input(a.problems)
            if r["schema"]=="astra.camera/1" and a.model:
                if r.get("model_id") and production._model_id(a.model)!=r["model_id"]:
                    raise ValueError("画角検査を実施したモデルと異なります。担当者は同じモデルまたは更新した検査結果を選択してください。")
                a.views=a.views or "mv"
                if a.width is None and a.height is None:
                    a.width,a.height=r["width"],r["height"]
            frames=(production.problem_clip(m,r,problem=a.problem if a.problem is not None else 1,
                    padding=a.padding if a.padding is not None else .5) if clip else production.focus_frames(m,r,limit=a.count))
        framing=_object(a.framing)
        if framing:
            if "view" in framing and framing["view"] not in ("front","side","three","back"):
                raise ValueError("担当者は固定カメラの view に front、side、three、back のいずれかを指定してください。")
            if "aspect" in framing and (not isinstance(framing["aspect"],list) or len(framing["aspect"])!=2):
                raise ValueError("担当者は固定カメラの aspect に幅と高さの画素数を配列で指定してください。")
            a.views=a.views or framing.get("view")
            if a.width is None and a.height is None and "aspect" in framing:
                a.width,a.height=framing["aspect"]
        result=production.render_preview(a.motion,a.out,model=a.model,frames=frames,views=a.views or "front",
                width=720 if a.width is None else a.width,height=900 if a.height is None else a.height,
                engine=a.engine,samples=a.samples,studio=a.studio,
                speed=a.speed,trail=a.trail,cache=a.cache,crf=a.crf,framing=framing,
                sheet_cols=a.cols,selection=a.count,**opts)
        if a.problems and clip:
            result.update(source_frames=[frames[0],frames[-1]],problem=a.problem or 1)
        return result
    raise ValueError("担当者は --help を参照して実行する処理を選択してください。")


def _review_input(path):
    obj=_object(path)
    validate(obj,"camera" if obj.get("schema")=="astra.camera/1" else "report",deep=False)
    return obj


def main(argv=None):
    for output in (sys.stdout,sys.stderr):
        if hasattr(output,"reconfigure"):
            output.reconfigure(encoding="utf-8",errors="replace")
    args=None
    try:
        args=_parser().parse_args(argv)
        for val in vars(args).values():
            if isinstance(val,float) and not math.isfinite(val):
                raise ValueError("担当者は数値の指定に有限の値を使ってください。")
        result=dispatch(args)
        ok=result.get("ready",True)
        print(encode(dict(ok=ok,command=args.command,**result)))
        return 0 if ok else 3
    except KeyboardInterrupt:
        message="担当者が処理を中断しました。"
        if getattr(args,"resume_dir",None):
            message+="担当者は同じ入力、検査設定、再開先で audit-mesh を再実行できます。処理は完了した区間だけを再利用します。"
        print(encode(dict(ok=False,command=getattr(args,"command",None),error="interrupted",message=message)),file=sys.stderr)
        return 130
    except (ValueError,RuntimeError,TypeError,LookupError,OverflowError,ImportError,OSError,ArithmeticError) as exc:
        if isinstance(exc,FileExistsError):
            code="exists"
            message=f"処理は既存の出力先を使えません。担当者は新しい保存先を指定してください。詳細は {exc} です。"
        elif isinstance(exc,OSError):
            code="io"
            message=f"処理がファイルを利用できません。担当者は場所、空き容量、アクセス権を確認してください。詳細は {exc} です。"
        elif isinstance(exc,(ValueError,RuntimeError)):
            code="request" if isinstance(exc,ValueError) else "execution"
            message=str(exc)
        else:
            code="format"
            message=f"ツールは入力を処理できません。担当者は JSON の項目、数値や依存関係を確認してください。詳細は {exc} です。"
        print(encode(dict(ok=False,command=getattr(args,"command",None),error=code,message=message)),file=sys.stderr)
        return 2
