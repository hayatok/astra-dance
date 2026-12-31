"""生成器は片側の指先から反対の指先まで、腕の各点を順に上げてつなぎます。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .channels import middle_tip
from .kinematics import T, aim, arm_pole, dot, mv, norm, project, rotation_vector, unit
from .rig import SIDES, branch
from .tracks import smooth


@dataclass
class _Wave:
    frames: slice
    phase: np.ndarray
    blend: np.ndarray
    peaks: np.ndarray
    lead: str
    tips: dict = field(default_factory=dict)

    def heights(self, side):
        """処理は片腕の指先、手首、肘、肩の順で強調量を返します。"""
        return self.peaks[:4] if side == self.lead else self.peaks[4:][::-1]

    def replace(self, values, desired):
        values[self.frames] += self.blend * (desired - values[self.frames])


def prepare(plan, beat, fields, up):
    """処理は拍を秒に換算し、指定区間の顔、胸、鎖骨、手の動作を差し替えます。"""
    windows = up["_arm_waves"] = []
    times = np.asarray(plan["score"]["times"], float)
    counts = np.arange(len(times))
    for row in plan.get("arm_waves", []):
        a, b = row["start"], row["end"]
        start, end = np.interp([a, b], counts, times)
        if end <= start:
            raise ValueError("担当者は腕のウェーブの開始拍より後に終了拍を指定してください。")
        k = slice(np.searchsorted(beat, a, side="right"), np.searchsorted(beat, b))
        if k.start >= k.stop:
            continue
        duration = end - start
        phase = (np.interp(beat[k], counts, times) - start) / duration
        # 処理は区間が短いときに、腕を開く準備と戻りに割り当てる時間の割合を増やします。
        quick = smooth((2.3 - duration) / 0.80)
        blend = smooth(phase / (0.20 + 0.05 * quick)) * smooth((1.0 - phase) / (0.223 + 0.042 * quick))
        gain = row.get("power", 1.0) * (1.0 - 0.28 * quick)
        centers = np.linspace(0.215, 0.762, 8)
        peaks = np.exp(-0.5 * ((phase - centers[:, None]) / 0.053) ** 2)
        # 処理は腕を小さく動かすときにも、胸の傾きと肩を上げる動きを見分けられるようにします。
        peaks[[0, 1, 2, 5, 6, 7]] *= gain
        peaks[3:5] *= 0.48 + 0.52 * gain
        wave = _Wave(k, phase, blend, peaks, row["side"])
        windows.append(wave)

        replace = wave.replace
        direction = 1 if wave.lead == "r" else -1
        turn = direction * (2.0 * smooth((phase - 0.183) / 0.548) - 1.0)
        shoulder = direction * (peaks[3] - peaks[4])
        replace(up["yaw"], np.deg2rad(10.0) * turn + 0.15 * up["yaw"][k])
        replace(up["tilt"], np.deg2rad(4.35 * shoulder - 3.75 * min(1.0, 1.55 * gain) * turn))
        replace(up["pitch"], 0.035 + 0.19 * up["pitch"][k])
        replace(up["gaze"], np.deg2rad(24.0) * turn)
        for side, _ in SIDES:
            _, wrist, _, shrug = wave.heights(side)
            replace(fields["body"][side + "_shrug"], -3.5 + 20.0 * shrug)
            replace(fields["body"][side + "_protract"], -1.0)
            replace(up["lines"][side], 0.0)
            hand = up["hands"][side]
            for column, value in enumerate(
                (0.92, 0.24, -0.055 + 0.18 * wrist - 0.09 * shrug, 0.52, -31.0, 0.0, 0.02)
            ):
                replace(hand[:, column], value)
            for curl in up["fingers"].get(side, {}).values():
                replace(curl, 0.034)


def _segment(length, height, depth, lateral, forward):
    """処理は骨の長さから高さと奥行きに使った分を引き、残りの横幅を求めます。"""
    z = np.clip(height / length, -0.83, 0.83)
    x = np.sqrt(np.maximum(0.0, 1.0 - z * z - depth * depth))
    return length * (x[:, None] * lateral + depth * forward + z[:, None] * [0.0, 0.0, 1.0])


def target(body, up, s, sign, goal):
    """処理は肩から肘までと肘から手首までの経路を決め、肘の向きと手首の目標を更新します。"""
    windows = up.get("_arm_waves")
    sk = body.sk
    upper, forearm = sk.arms[s]
    if not windows or min(upper, forearm) < 1e-8:
        return goal
    reach = upper + forearm
    name = sk.roles[s + "_upper_arm"]
    origin = body.location(name)
    chest = body.inherited(sk.roles.get(s + "_collar", name))
    parent = body.inherited(name)
    result = goal.copy()
    for wave in windows:
        k = wave.frames
        yaw = np.arctan2(chest[k, 1, 0], chest[k, 0, 0])
        lateral = sign * np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
        forward = np.column_stack([np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)])
        tip, wrist, elbow, _ = wave.heights(s)
        # 演者は肩の間を動きが伝わる間に、一方の腕を下げながら反対の腕を上げます。
        lag = (wave.phase - 0.4885) * (1 if s == wave.lead else -1)
        arm_down = smooth((lag + 0.058) / 0.287)
        hand_down = smooth((lag + 0.075) / 0.267)
        base = body.root[k, 2] + sk.head[name][2] - sk.pelvis[2] - 0.070 * reach
        elbow_z = base + reach * (0.014 + 0.238 * elbow - 0.307 * arm_down)
        wrist_z = base + reach * (-0.056 + 0.254 * wrist - 0.606 * hand_down)
        tip_z = base + reach * (-0.12 + 0.35 * tip - 0.788 * hand_down)
        wave.tips[s] = tip_z, unit(lateral + 0.27 * forward)
        shoulder = origin[k]
        a = _segment(upper, elbow_z - shoulder[:, 2], 0.01, lateral, forward)
        b = _segment(forearm, wrist_z - shoulder[:, 2] - a[:, 2], 0.435, lateral, forward)
        weight = wave.blend
        result[k] += (shoulder + a + b - goal[k]) * (weight / (1.6 - 0.60 * weight))[:, None]

        # 処理は肩と手首を結ぶ軸の周りで、元の肘の方向から目標の方向までの角度を求めます。
        axis = unit(result[k] - shoulder)
        pole = arm_pole(parent[k], up["hands"][s][k], sign)
        old = unit(project(pole, axis))
        wanted = unit(project(a, unit(a + b)))
        angle = sign * np.arctan2(dot(axis, np.cross(old, wanted)), dot(old, wanted))
        swivel = up["swivel"][s][k]
        delta = np.unwrap(angle - swivel)
        delta -= np.round(delta[len(delta) // 2] / (2 * np.pi)) * (2 * np.pi)
        swivel += weight * delta
    return result


def fingers(body, up, s):
    """処理は中指の先か手の骨の先を目標の高さに近づけ、手首から先の位置を求め直します。"""
    waves = [wave for wave in up.get("_arm_waves", []) if s in wave.tips]
    if not waves:
        return
    sk = body.sk
    hand = sk.roles[s + "_hand"]
    end = middle_tip(sk, s) or hand
    body.ensure(end)
    tail = sk.world.T @ (np.asarray(sk.bones[end]["tail"]) - sk.origin)
    if end == hand:
        # 指がない場合、手の骨が前腕とほぼ直交するリグでは骨の先から指の向きを推測できません。
        forearm = sk.point(s + "_forearm")
        if dot(unit(sk.head[hand] - forearm), unit(tail - sk.head[hand])) < 0.55:
            return
    basis = sk.axes[hand]
    parent = body.inherited(hand)
    local = body.local[hand].copy()
    for wave in waves:
        k = wave.frames
        tip = body.pos[end][k] + mv(body.delta[end][k], tail - sk.head[end])
        current = tip - body.pos[hand][k]
        height, direction = wave.tips[s]
        length = norm(current)
        z = np.clip((height - body.pos[hand][k, 2]) / np.maximum(length, 1e-8), -0.75, 0.75)
        wanted = direction * np.sqrt(1.0 - z[:, None] ** 2) + z[:, None] * [0.0, 0.0, 1.0]
        rotation = Rotation.from_matrix(aim(current, wanted)).as_rotvec()
        # 処理は向きがほぼ逆の補助骨や、長さを取れない手先を使った急回転を避けます。
        angle = norm(rotation)
        gain = np.minimum(1.0, np.deg2rad(59.0) / np.maximum(angle, 1e-8))
        gain *= smooth((np.pi - angle) / 0.55) * (length > 0.01 * sum(sk.arms[s]))
        if end == hand:
            # 手の骨だけで指先を近似する場合、処理は推定方向への補正を弱めます。
            gain *= 0.72
        correction = rotation_vector(rotation * (gain * wave.blend)[:, None])
        local[k] = basis.T @ T(parent[k]) @ correction @ body.delta[hand][k] @ basis
    # Body.set はボーンの回転制限を適用し、指定角度との差を記録します。
    body.set(hand, local=local)
    for name in sk.order:
        if hand in branch(sk.bones, name)[:-1]:
            body.set(name, local=body.local.get(name))
