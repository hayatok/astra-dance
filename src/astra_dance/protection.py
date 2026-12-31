"""補正処理は計画の着点を実時刻に変換し、指定した手の運動を保ちます。"""

from __future__ import annotations

from copy import deepcopy
from math import ceil, floor

import numpy as np
from scipy.ndimage import distance_transform_edt

from .rig import branch
from .tracks import smooth, timeline
from .validation import validate


def increased_counts(before, after):
    """比較処理は、同じ種類で指摘件数が増えた項目に絞って件数を返します。"""
    a, b = before["summary"]["counts"], after["summary"]["counts"]
    return {
        code: {"before": a.get(code, 0), "after": n, "delta": n - a.get(code, 0)}
        for code, n in sorted(b.items())
        if n > a.get(code, 0)
    }


def same_pose(original, candidate):
    """処理は回転の符号と、動作を再計算したときの最終桁の丸めを動作の変更から除きます。"""
    # motion._pack は腰の位置と局所回転を小数点以下 8 桁で記録します。
    tolerance = {"atol": 1e-8, "rtol": 4 * np.finfo(float).eps}
    if not np.allclose(original["root"], candidate["root"], **tolerance):
        return False
    a, b = original["rotations"], candidate["rotations"]
    neutral = [1.0, 0.0, 0.0, 0.0]
    for name in a.keys() | b.keys():
        q = np.asarray(a.get(name, neutral))
        r = np.asarray(b.get(name, neutral))
        if np.array_equal(q, r):
            continue
        sign = np.where(np.sum(q * r, axis=-1, keepdims=True) < 0, -1, 1)
        if not np.allclose(q, r * sign, **tolerance):
            return False
    return True


def _spans(motion, rules):
    plan, fps, count = motion["plan"], motion["fps"], motion["frames"]
    times = np.asarray(plan["score"]["times"])
    ticks = np.arange(len(times))
    end = len(times) - 1
    hands = plan["hands"]
    _, beats, _ = timeline(plan, fps)
    if len(beats) != count or not np.allclose(beats, motion["beat"], atol=1e-7, rtol=0):
        raise ValueError("計画と動作の拍時刻が一致しません。担当者は元の計画から動作を生成し直してください。")

    def frame(beat):
        return float(np.interp(beat, ticks, times)) * fps

    for number, rule in enumerate(rules, 1):
        sides = rule.get("side", "both")
        sides = "lr" if sides == "both" else sides
        left, right = rule.get("beats", [0, end])
        beat = rule.get("beat")
        if not 0 <= left < right <= end or (beat is not None and not 0 <= beat <= end):
            raise ValueError(
                f"担当者は保護指定 {number} の拍を 0 から {end} の範囲で昇順に指定してください。"
            )
        if "beats" in rule and "motif" not in rule:
            # 処理は初拍前の余白を保護対象に含めないように、拍の時刻から直接境界を求めます。
            start = ceil(frame(left) - 1e-8)
            stop = ceil(frame(right) - 1e-8)
            if stop <= start:
                raise ValueError(
                    f"保護指定 {number} にフレームがありません。担当者は拍の範囲を広げてください。"
                )
            for side in sides:
                yield {"rule": number, "side": side, "beats": [left, right], "frames": [start + 1, stop]}
            continue
        matched = False
        for i, key in enumerate(hands):
            at = key["beat"]
            if "motif" in rule and key.get("motif") != rule["motif"]:
                continue
            if beat is not None and abs(at - beat) > 1e-7:
                continue
            if "beats" in rule and not left <= at < right:
                continue
            matched = True
            nxt = hands[i + 1] if i + 1 < len(hands) else {"beat": end}
            for side in sides:
                arrival = at + key.get(side + "_delay", 0)
                hold = key.get("hold", 0)
                stop_at = max(
                    min(at + hold, nxt["beat"]),
                    min(arrival + hold, nxt["beat"] + nxt.get(side + "_delay", 0)),
                )
                # 処理はフレーム間の着点を保つため、着点を挟む二つの標本も選びます。
                start = min(count - 1, floor(frame(min(at, arrival)) + 1e-8))
                stop = min(count, max(ceil(frame(max(at, arrival)) - 1e-8) + 1, ceil(frame(stop_at) - 1e-8)))
                yield {
                    "rule": number,
                    "side": side,
                    "motif": key.get("motif"),
                    "beat": at,
                    "arrival": arrival,
                    "beats": [min(at, arrival), stop_at],
                    "frames": [start + 1, stop],
                }
        if not matched:
            raise ValueError(
                f"保護指定 {number} に対応する手の着点がありません。担当者は計画の hands で "
                "motif と beat を確認するか、beats で保護区間を指定してください。"
            )


class Protection:
    """処理は左右の手を独立に保ち、両手の位置に影響する骨には両側の制約を適用します。"""

    def __init__(self, motion, config, fade):
        validate(config, "protection")
        self.config = deepcopy(config)
        self.spans = list(_spans(motion, config["rules"]))
        n = motion["frames"]
        self.locked = {s: np.zeros(n, bool) for s in "lr"}
        self.attempts = {s: np.zeros(n, bool) for s in "lr"}
        self.active = np.zeros(n, bool)
        for item in self.spans:
            a, b = item["frames"]
            self.locked[item["side"]][a - 1 : b] = True
        self.locked["lr"] = self.locked["l"] | self.locked["r"]
        self.scale = {}
        for side, mask in self.locked.items():
            if mask.any():
                self.scale[side] = smooth(distance_transform_edt(~mask) / (min(fade, n) + 1))

        rig = motion["rig"]
        self.roles = rig["roles"]
        bones = rig["bones"]
        self.chains = {}
        for side in "lr":
            hand = self.roles[side + "_hand"]
            # 処理は手首の親と子をたどり、指の名前や階層に依存せずに回転を保護します。
            self.chains[side] = set(branch(bones, hand)) | {
                name for name in bones if hand in branch(bones, name)
            }
        self.editable = False

    def sides(self, name):
        return "".join(s for s in "lr" if name in self.chains[s])

    def weight(self, u, sides):
        for side in sides:
            self.attempts[side] |= u > 0
        weight = u * self.scale[sides] if sides in self.scale else u
        self.active |= weight > 0
        self.editable |= bool(np.any(weight))
        return weight

    def restore(self, original, fixed):
        """処理は再計算時の丸めや回転の符号反転が保護対象に残らないようにします。"""
        both = self.locked["lr"]
        fixed["root"][both] = np.asarray(original["root"])[both]
        for channel in ("positions", "targets", "rotations"):
            for key, values in fixed[channel].items():
                if key not in original[channel]:
                    continue
                if channel == "rotations":
                    sides = self.sides(key)
                elif key in self.roles:
                    sides = self.sides(self.roles[key])
                elif key in ("l_tip", "r_tip", "l_request", "r_request"):
                    sides = key[0]
                else:
                    continue
                if sides and sides in self.scale:
                    mask = self.locked[sides]
                    values[mask] = np.asarray(original[channel][key])[mask]

    def decision(self, before, after, diff, *, unchanged):
        """処理は指定区間に重なる両手の保持時間も比較し、原案に戻す理由を記録します。"""
        reasons = list(diff["reasons"])
        conflicts = []
        holds = []
        measured = {h["beat"]: h for h in after["choreography"]["holds"]}
        for mark in before["choreography"]["holds"]:
            a, b = mark["frames"]
            if not self.locked["lr"][a - 1 : b].any():
                continue
            changed = measured.get(mark["beat"], {})
            item = {
                "beat": mark["beat"],
                "frames": [a, b],
                "before_s": mark["held_s"],
                "after_s": changed.get("held_s"),
            }
            holds.append(item)
            if item["before_s"] != item["after_s"] or changed.get("frames") != mark["frames"]:
                conflicts.append(dict(code="held_s", **item))
        if conflicts:
            reasons.append(
                "補正案は保護区間で両手が静止する時間を変えました。担当者は前後の移行と反対の手を確認してください。"
            )
        overlap = []
        for span in self.spans:
            a, b = span["frames"]
            if self.attempts[span["side"]][a - 1 : b].any():
                overlap.append(dict(code="protected", **span))
        if not self.editable and overlap:
            reasons.append(
                "保護条件が修正対象全体にかかっています。担当者は conflicts の拍と左右を確認し、別の区間を選んでください。"
            )
        elif unchanged:
            reasons.append(
                "補正処理は動作を変更できませんでした。担当者は修正方法と対象区間を確認してください。"
            )
        if reasons:
            conflicts.extend(overlap)
        samples = [
            {k: issue[k] for k in ("code", "part", "frames", "beats")}
            for issue in after["issues"]
            if issue["code"] in diff["increased"]
        ]
        return {
            "accepted": not reasons,
            "reasons": reasons,
            "before": diff["before"],
            "after": diff["after"],
            "increased": diff["increased"],
            "increased_samples": samples[:6],
            "protected": {
                "frames": {s: int(self.locked[s].sum()) for s in "lr"},
                "spans": len(self.spans),
                "overlapping_spans": len(overlap),
                "items": self.spans[:6],
            },
            "holds": holds[:6],
            "total_holds": len(holds),
            "conflicts": conflicts[:6],
            "total_conflicts": len(conflicts),
        }
