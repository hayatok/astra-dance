"""担当者はローカルの抜粋ファイルと区間表から比較用の集計と確認画像を作成します。"""

from pathlib import Path
import argparse
import json
import sys
import traceback

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from astra_dance.reference import analyze, load_estimator


def measure(root, entries):
    output = root/'audit'
    output.mkdir(exist_ok=True)
    cv.setNumThreads(2)
    estimator = load_estimator(root/'det.onnx',root/'pose.onnx')
    for code, lo, hi, x, y, rate in entries:
        fname = root/'videos'/(code+'.mp4')
        offset = int(code[12:] or 0)
        name = f"{code}_{lo}"
        if (output/(name+'.json')).exists() or not fname.exists():
            continue
        thumbs=[]
        tick = np.linspace(lo+.01,hi-.15,16)
        def check(t, im, box, pts, sc, err):
            if len(thumbs)==16 or t+offset<tick[len(thumbs)]:
                return
            canvas=im.copy()
            if box is not None:
                l,u,r,d=box.astype(int)
                cv.rectangle(canvas,(l,u),(r,d),(0,0,255) if err else (100,245,220),2)
                for a,b in [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(12,14),(13,15),(14,16)]:
                    if min(sc[a],sc[b])>.34:
                        cv.line(canvas,tuple(pts[a].astype(int)),tuple(pts[b].astype(int)),(0,188,255),3)
                margin=max(26,int((d-u)*.18))
                mid=(l+r)//2
                w=max((r-l)//2+margin,int((d-u)*.64))
                canvas=canvas[max(0,u-margin):d+margin,max(0,mid-w):mid+w]
            h,w=canvas.shape[:2]
            scale=min(206/w,195/h)
            im=cv.resize(canvas,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
            tile=np.zeros((220,210,3),dtype=np.uint8)
            tile[:im.shape[0],:im.shape[1]]=im
            cv.putText(tile,f'{t+offset:.2f} {err}',(4,213),0,.45,(245,245,245),1,cv.LINE_AA)
            thumbs.append(tile)
        try:
            rec=analyze(fname,lo-offset,hi-offset,(x,y),estimator,sample_fps=rate,collect=check)
            rec.update(source_id=code[:11],offset=offset,interval=[lo,hi],target=[x,y],requested_fps=rate)
            print(name,rec["usable_fraction"],rec["score_median"],rec["center_match"],rec["camera"],flush=True)
            if thumbs:
                while len(thumbs)<16:
                    thumbs.append(np.zeros_like(thumbs[0]))
                cv.imwrite(str(output/(name+'.jpg')),np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,16,4)]))
            (output/(name+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8')
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="解析器は許諾済みのローカル映像から検査用の集計を作ります。")
    parser.add_argument("root",type=Path,help="担当者は推定器と videos フォルダーがある調査先を指定します。")
    parser.add_argument("windows",type=Path,help="担当者は調査区間の配列を記録した JSON を指定します。")
    args=parser.parse_args()
    measure(args.root,json.loads(args.windows.read_text(encoding='utf8')))
