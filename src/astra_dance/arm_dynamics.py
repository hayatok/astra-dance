"""生成器は手が指定位置へ着くまでの間に、鎖骨の動きと肘の伸び方を調整します。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from .kinematics import T, euler, limits, norm, unit
from .tracks import lowpass, smooth


def _between(keys, beat, side, fps):
    """処理は左右の手がそれぞれ到着する時刻と、姿勢を保つ期間を補間の対象から外します。"""
    marked = np.zeros(len(beat), dtype=bool)
    for key in keys:
        start = key["beat"] + key.get(side + "_delay", 0.0)
        stop = start + key.get(side + "_hold", key.get("hold", 0.0))
        first = np.searchsorted(beat, start)
        nearest = min((max(0, first - 1), min(len(beat) - 1, first)), key=lambda i: abs(beat[i] - start))
        marked[nearest] = True
        if stop > start:
            marked[first : np.searchsorted(beat, stop, side="right")] = True
    if not marked.any():
        return np.ones(len(beat))
    distance = distance_transform_edt(~marked) / fps
    return 0.5 - 0.5 * np.cos(np.pi * np.minimum(1.0, distance / 0.21))


def _free_chain(body, side):
    """処理は直接つながり、回転を別の制御に任せていない腕だけに鎖骨の先行を加えます。"""
    sk = body.sk
    if sk.rig.get("controls") or side + "_collar" not in sk.roles:
        return False
    chain = [sk.roles[side + "_" + k] for k in ("collar", "upper_arm", "forearm", "hand")]
    if any(body.parent(child) != parent for parent, child in zip(chain, chain[1:])):
        return False
    return _free_rotation(sk, chain)


def _free_rotation(sk, chain):
    for name in chain:
        bone = sk.bones[name]
        if (
            not bone["inherit_rotation"]
            or bone.get("driven_rotation")
            or any(bone.get("locks", []))
            or limits(bone)
            or any(
                c.get("influence", 0) and not c["mute"] and c["type"] != "LIMIT_SCALE"
                for c in bone.get("constraints", [])
            )
        ):
            return False
    return True


def adjust(body, side, target, keys, beat):
    """処理は手の目標を保って肩を少し先に動かし、肘が伸び切る手前で到達距離を求め直します。"""
    sk, fps = body.sk, body.fps
    weight = _between(keys, beat, side, fps)
    if _free_chain(body, side):
        collar = sk.roles[side + "_collar"]
        parent = body.inherited(collar)
        local = euler(T(parent) @ body.delta[collar], "xyz")
        velocity = np.gradient(lowpass(local, 0.09, fps), axis=0) * fps
        velocity[:, 0] = 0.0
        maximum = np.deg2rad(3.0)
        advance = maximum * np.tanh(0.017 * velocity / maximum)
        local += lowpass(advance * weight[:, None], 0.035, fps)
        body.set(collar, world=parent @ Rotation.from_euler("xyz", local).as_matrix())

    start = body.location(sk.roles[side + "_upper_arm"])
    ray = target - start
    reach = sum(sk.arms[side])
    a, b = np.asarray(sk.arms[side]) / reach
    distance = np.minimum(norm(ray) / reach, 0.988)
    # 手首と肩の距離がほとんど変わらない場面でも、伸展の限界では肘の角度が急に変わります。
    bend = np.arccos(np.clip((distance**2 - a * a - b * b) / (2 * a * b), -1.0, 1.0))
    eased = np.sqrt(np.maximum(0.0, a * a + b * b + 2 * a * b * np.cos(lowpass(bend, 0.040, fps))))
    active = lowpass(smooth((distance - 0.78) / 0.19), 0.065, fps)
    distance += 0.8 * weight * active * (eased - distance)
    return start + unit(ray) * (distance * reach)[:, None]
