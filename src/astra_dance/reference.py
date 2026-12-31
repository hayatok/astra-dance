"""映像解析器は指定した人物の動きと撮影条件を画面上で測定します。"""

from __future__ import annotations

import contextlib
import io
from importlib.util import find_spec
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d


def runs(mask):
    marks = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.where(marks == 1)[0], np.where(marks == -1)[0]))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def camera(prev, gray, cv):
    """解析器は画面周縁の特徴点から共通の移動と拡大を推定します。"""
    if prev is None:
        return 0., 0., False, False
    h, w = gray.shape
    delta = np.mean(cv.absdiff(prev, gray))
    mask = np.full_like(prev, 255)
    mask[h//5:h*9//10, w//6:w*5//6] = 0
    p = cv.goodFeaturesToTrack(prev, 90, 0.015, 9, mask=mask)
    if p is not None and len(p) >= 9:
        q, ok, err = cv.calcOpticalFlowPyrLK(prev, gray, p, None, winSize=(19, 19), maxLevel=2)
        valid = ok[:, 0].astype(bool) & (err[:, 0] < 18)
        if valid.sum() >= 8:
            m, fit = cv.estimateAffinePartial2D(p[valid], q[valid], ransacReprojThreshold=1.9)
            if m is not None and fit.sum() >= 7:
                center = np.array([w/2, h/2])
                motion = norm(m[:, :2] @ center + m[:, 2] - center) / w
                zoom = abs(norm(m[0, :2]) - 1)
                return float(motion), float(zoom), bool(delta > 40), True
    return 0., 0., bool(delta > 24), False


def load_estimator(det, pose):
    if not all(Path(p).is_file() for p in (det, pose)):
        raise ValueError("解析器は人物検出と関節推定のファイルを必要とします。担当者はローカルの ONNX ファイルを指定してください。")
    try:
        if not find_spec("cv2") or not find_spec("av"):
            raise ImportError
        import rtmlib
    except ImportError as e:
        raise ValueError("映像解析には追加のパッケージが必要です。担当者は astra-dance[reference] をインストールしてください。") from e
    with contextlib.redirect_stdout(io.StringIO()):
        return rtmlib.BodyWithFeet(det=str(det), det_input_size=(416, 416),
                                   pose=str(pose), pose_input_size=(192, 256),
                                   backend="onnxruntime")


def analyze(video, start, end, target, estimator, *, sample_fps=24, collect=None):
    """解析器は対象の最初の胴の座標と区間を入力として受け取り、集計値を返します。"""
    import cv2 as cv
    import av
    if not (0 <= start < end and len(target)==2 and all(0 <= x <= 1 for x in target)
            and 1 <= sample_fps <= 120):
        raise ValueError("担当者は開始秒、終了秒、画面内の胴の位置を 0 から 1 の座標で指定してください。")
    tic = time.perf_counter()
    prev = center = box = None
    velocity = np.zeros(2)
    samples, stamps, scores, camera_stats, invalid, numbers, central = [], [], [], [], [], [], []
    path=Path(video).resolve(strict=True)
    if not path.is_file():
        raise ValueError("担当者は通常の動画ファイルを指定してください。")
    with av.open(str(path),options={"protocol_whitelist":"file"}) as v:
        if not v.streams.video:
            raise ValueError("解析器は入力に映像を見つけられません。担当者は映像が入ったファイルを指定してください。")
        stream = v.streams.video[0]
        hz = float(stream.average_rate or stream.guessed_rate or sample_fps)
        w0, h0 = stream.codec_context.width, stream.codec_context.height
        step = max(1, round(hz/sample_fps))
        fps = hz/step
        base = float((stream.start_time or 0)*stream.time_base)
        v.seek(int((base+start)*av.time_base), backward=True)
        count = 0
        for frame in v.decode(stream):
            if frame.time is None:
                continue
            t = frame.time-base
            if t+1e-6 < start:
                continue
            if t >= end:
                break
            count += 1
            if (count-1)%step:
                continue
            factor = min(1., 1440/max(w0, h0))
            w, h = round(w0*factor), round(h0*factor)
            image = frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
            gray = cv.cvtColor(cv.resize(image, (max(96,w//3), max(96,h//3))), cv.COLOR_BGR2GRAY)
            cam = camera(prev, gray, cv)
            prev = gray
            boxes = np.asarray(estimator.det_model(image)).reshape(-1,4)
            chosen = None
            err = ""
            joint = np.full((26, 2), np.nan)
            conf = np.zeros(26)
            nearest = None
            if cam[2]:
                err = "cut"
            if len(boxes):
                centers = (boxes[:, :2]+boxes[:, 2:])*.5
                sizes = np.maximum(1., boxes[:, 3]-boxes[:, 1])
                if box is None:
                    distance = norm(centers-np.array(target)*[w,h])
                else:
                    oldheight = max(1.,box[3]-box[1])
                    distance = norm(centers-(center+velocity))/oldheight + .28*np.abs(np.log(sizes/oldheight))
                index = int(np.argmin(distance))
                nearest = int(np.argmin(abs(centers[:,0]-w*.5))) == index
                chosen = boxes[index]
                if box is not None and distance[index] > .29:
                    err = err or "identity"
                if center is not None:
                    velocity = .55*velocity+.45*(centers[index]-center)
                center, box = centers[index], chosen
                pts, sc = estimator.pose_model(image, bboxes=boxes[index:index+1])
                if len(pts):
                    joint, conf = pts[0].astype(float), sc[0].astype(float)
                    core = [5,6,11,12,13,14,15,16,9,10]
                    xy = joint[core]
                    if np.any((xy<0)|(xy>=[w,h])):
                        err = err or "cropped"
                    if np.min(conf[core]) < .34 or np.mean(conf[core]) < .53:
                        err = err or "confidence"
                    if sizes[index]<h*.195:
                        err = err or "scale"
                else:
                    err = err or "pose"
            else:
                err = err or "person"
            if collect:
                collect(t, image, chosen, joint, conf, err)
            samples.append(joint)
            scores.append(conf)
            camera_stats.append(cam)
            stamps.append(t)
            invalid.append(err)
            numbers.append(len(boxes))
            central.append(nearest)
    if len(stamps) < 5:
        raise ValueError("解析器は十分なフレームを読めません。担当者は映像の長さと解析区間を確認してください。")
    result = summarize(np.asarray(samples), np.asarray(scores), np.asarray(stamps), invalid, fps)
    cams = np.array(camera_stats)
    valid = cams[:,3] > .5
    result.update(width=w0,height=h0,fps=round(hz,5),samples=len(stamps),tracking_fps=round(fps,4),
                  first_s=round(stamps[0],4),last_s=round(stamps[-1],4),
                  median_people=float(np.median(numbers)),
                  center_match=round(float(np.mean([v for v in central if v is not None])),3) if any(v is not None for v in central) else None,
                  processing_s=round(time.perf_counter()-tic,3),
                  camera=dict(coverage=round(float(valid.mean()),3),
                              cut_candidates_s=[round(stamps[i],3) for i in np.where(cams[:,2]>.5)[0]],
                              pan_p90_width_per_s=qt(cams[valid,0]*fps,.9),
                              zoom_p90_per_s=qt(cams[valid,1]*fps,.9)))
    result["limits"] = "解析器は画面内の動きを計測しました。担当者は入れ替わり、奥行き、接地、カメラ移動の影響を別途確認してください。"
    return result


def qt(x,p=.5):
    data = np.asarray(x)
    data = data[np.isfinite(data)]
    return round(float(np.quantile(data,p)),4) if len(data) else None


def _limb_contrast(speed, wrist_distance, motion):
    """処理は両手首と両足首の速度を別々に順位付けし、同じ標本での重なりを測ります。"""
    # 処理は既存の速度表示に精度をそろえ、静止中の丸め誤差を順位の差に含めません。
    speeds = np.round(speed[np.isfinite(speed).all(axis=1)], 4)
    median, peak = motion["limb_speed_p50"], motion["limb_speed_p90"]
    result = {
        "velocity_samples": len(speeds),
        "fast_wrist_samples": 0,
        "fast_ankle_samples": 0,
        "hand_led_fraction": None,
        "foot_led_fraction": None,
        "both_fast_fraction": None,
        "one_sided_fraction": None,
        "limb_speed_p90_over_p50": (
            round(peak / median, 4) if median is not None and median > 0.01 and peak is not None else None
        ),
        "wrist_distance_p10": qt(wrist_distance, 0.1),
        "wrist_distance_p90": qt(wrist_distance, 0.9),
    }
    if not len(speeds):
        return result
    wrists, ankles = speeds[:, :2].mean(axis=1), speeds[:, 2:].mean(axis=1)
    w50, w75 = np.quantile(wrists, [0.5, 0.75])
    a50, a75 = np.quantile(ankles, [0.5, 0.75])
    fast_wrists, fast_ankles = wrists > w75, ankles > a75
    result["fast_wrist_samples"] = int(fast_wrists.sum())
    result["fast_ankle_samples"] = int(fast_ankles.sum())
    if fast_wrists.any() or fast_ankles.any():
        result["hand_led_fraction"] = round(float(np.mean(fast_wrists & (ankles <= a50))), 4)
        result["foot_led_fraction"] = round(float(np.mean(fast_ankles & (wrists <= w50))), 4)
        result["both_fast_fraction"] = round(float(np.mean(fast_wrists & fast_ankles)), 4)
    if fast_wrists.any():
        pair = speeds[fast_wrists, :2]
        result["one_sided_fraction"] = round(float(np.mean(pair.max(axis=1) >= 2 * pair.min(axis=1))), 4)
    return result


def summarize(p, scores, times, invalid, fps):
    """計測処理は短い欠測を埋めず、連続する有効区間で微分します。"""
    from .expansion import expansion

    good = np.array([not e for e in invalid])
    torso = norm(p[:,5:7].mean(axis=1)-p[:,11:13].mean(axis=1))
    usable = np.isfinite(p[:, [5, 6, 9, 10, 11, 12, 15, 16]]).all(axis=(1, 2))
    for i in np.flatnonzero(good & (~usable | (torso <= 0) | ~np.isfinite(times))):
        invalid[i] = "geometry" if not usable[i] or torso[i] <= 0 else "time"
        good[i] = False
    if good.any():
        size = np.nanmedian(torso[good])
        for i in range(len(times)):
            if good[i] and (torso[i] < size*.58 or torso[i]>size*1.45):
                invalid[i]="torso"
                good[i]=False
            if i and good[i] and good[i-1] and (
                not 0 < times[i]-times[i-1] <= 1.7/fps
                or norm(p[i,11:13].mean(axis=0)-p[i-1,11:13].mean(axis=0)) > size*.49
            ):
                invalid[i]="jump"
                good[i]=False
    spans=[(i,j) for i,j in runs(good) if j-i>=max(5,round(.46*fps))]
    keep=np.zeros(len(good),bool)
    for a,b in spans:
        keep[a:b]=True
    from collections import Counter
    out=dict(score_median=qt(scores[:,[5,6,9,10,11,12,13,14,15,16]].mean(axis=1)),
             usable_fraction=round(float(keep.mean()),4),
             discarded=dict(Counter(e for e in invalid if e)),
             short_runs=int(good.sum()-keep.sum()),
             accepted_s=[[round(times[a],3),round(times[b-1],3)] for a,b in spans])
    out["expansion"] = expansion(p, torso, times, spans, fps)
    if not spans:
        out["motion"]=None
        return out
    scale=np.median(torso[keep])
    joint_speeds=[]
    posture=[]
    for a,b in spans:
        z=gaussian_filter1d(p[a:b]/scale,max(.55,.055*fps),axis=0,mode="nearest")
        hip=z[:,11:13].mean(axis=1)
        mid=z[:,5:7].mean(axis=1)
        rel=z-hip[:,None,:]
        vel=norm(np.gradient(rel,times[a:b],axis=0))
        knee1=z[:,11:13]-z[:,13:15]
        knee2=z[:,15:17]-z[:,13:15]
        cosine=(knee1*knee2).sum(axis=2)/np.maximum(1e-6,norm(knee1)*norm(knee2))
        bend=180-np.rad2deg(np.arccos(np.clip(cosine,-1.,1.)))
        radius=norm(z[:,9:11]-z[:,5:7])
        tilt=np.rad2deg(np.arctan2(mid[:,0]-hip[:,0],hip[:,1]-mid[:,1]))
        face_dist=norm(z[:,9:11]-z[:,0,None,:])
        hand_gap=abs(rel[:,9,1]-rel[:,10,1])
        posture.append(np.column_stack([radius.mean(axis=1),abs(tilt),bend.mean(axis=1),hand_gap,
                                         face_dist.min(axis=1),hip[:,1],rel[:,9:11,1].min(axis=1),
                                         norm(z[:,9]-z[:,10])]))
        joint_speeds.append(vel[1:-1])
    vel=np.vstack(joint_speeds)
    pose=np.vstack(posture)
    combined=np.mean(vel[:,[9,10,15,16]],axis=1)
    out["motion"]=dict(arm_radius_p90=qt(pose[:,0],.90),torso_tilt_p90_deg=qt(pose[:,1],.90),
            projected_knee_bend_p50_deg=qt(pose[:,2]),hand_height_gap_p50=qt(pose[:,3]),
            wrist_near_nose_fraction=round(float(np.mean(pose[:,4]<.28)),4),
            hip_y_spread=round(float(np.percentile(pose[:,5],90)-np.percentile(pose[:,5],10)),4),
            limb_speed_p10=qt(combined,.1),limb_speed_p50=qt(combined),limb_speed_p90=qt(combined,.9),
            speed_p75={k:qt(vel[:,ix],.75) for k,ix in
                      {"shoulder":[5,6],"elbow":[7,8],"wrist":[9,10],"ankle":[15,16]}.items()})
    out["motion"]["contrast"] = _limb_contrast(vel[:, [9, 10, 15, 16]], pose[:, 7], out["motion"])
    return out
