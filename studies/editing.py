"""集計処理はカットの候補と明るさの変化を抜粋の映像から計測します。"""

import argparse
from pathlib import Path
import json

import cv2 as cv
import av
import numpy as np
from scipy.signal import find_peaks


def scan(path):
    scores = []
    fractions = []
    times = []
    off = float(path.stem[12:] or 0)
    prev = None
    with av.open(str(path)) as v:
        stream = v.streams.video[0]
        start = (stream.start_time or 0)*float(stream.time_base)
        fps = float(stream.average_rate)
        w = stream.codec_context.width
        h = stream.codec_context.height
        begin = 26 if not off else 0
        v.seek(int((begin+start)*av.time_base))
        for f in v.decode(stream):
            if f.time is None:
                continue
            t = f.time-start
            if t < begin:
                continue
            if t >= begin+24:
                break
            color = f.reformat(width=160, height=90, format="bgr24").to_ndarray()
            if prev is not None:
                d = cv.absdiff(color,prev).mean(axis=2)
                scores.append(float(d.mean()))
                fractions.append(float(np.mean(d>30)))
                times.append(t+off)
            prev = color
    scores = np.asarray(scores)
    candidates = find_peaks(scores,height=20,prominence=12,distance=max(1, round(fps*.18)))[0]
    peaks = [round(times[i],3) for i in candidates if fractions[i]>.26]
    return dict(source_id=path.stem[:11],offset=off,
                sample_start=begin+off,sample_end=round(times[-1],3),
                width=w,height=h,fps=round(fps,5),samples=len(times)+1,
                frame_mae_p50=round(float(np.median(scores)),3),
                frame_mae_p95=round(float(np.quantile(scores,.95)),3),
                change_candidates_s=peaks)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description="担当者は調査対象の動画を指定し、画面変化の時刻を記録します。")
    p.add_argument('directory',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    result=[]
    cv.setNumThreads(2)
    for path in sorted(args.directory.glob("*.mp4")):
        with av.open(str(path)) as source:
            codec=source.streams.video[0].codec_context
            if min(codec.width,codec.height)<720:
                continue
        data=scan(path)
        print(path.name,len(data["change_candidates_s"]),data['frame_mae_p50'],flush=True)
        result.append(data)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
