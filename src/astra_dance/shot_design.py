"""撮影計画の作成処理は同じ動作を複数のカメラで比較し、拍ごとの撮影指示を提案します。"""

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .camera import AXES, LENS, SENSOR, camera_track, validate_shots
from .io import fingerprint
from .motion import validate_motion
from .refine import motion_id

_SCHEMA = "astra.shot-design/1"
_PACES = {"flow": 8.0, "balanced": 5.5, "rapid": 3.25}
_FOCUS = ("auto", "full", "feet", "arms", "face")
_RATIO = LENS / SENSOR


def _length(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x / np.maximum(_length(x)[..., None], 1.0e-9)


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _numeric(value, lower, upper):
    return type(value) in (float, int) and lower <= value <= upper


def _dimensions(width, height):
    if any(type(v) != int or v % 2 or not 128 <= v <= 8192 for v in (width, height)):
        raise ValueError("担当者は画面の幅と高さを 128 から 8192 までの偶数で指定してください。")


def _directions(brief, end):
    brief = {} if brief is None else brief
    if not isinstance(brief, dict) or brief.keys() - {"focus", "pace", "angle", "guides"}:
        raise ValueError(
            "担当者は撮影の指示を focus、pace、angle、guides を使ったオブジェクトで指定してください。"
        )
    pace = brief.get("pace", "balanced")
    guides = brief.get("guides", [])
    if not isinstance(pace, str) or pace not in _PACES or not isinstance(guides, list):
        raise ValueError(
            "担当者は pace に flow、balanced、rapid のいずれかを、guides に配列を指定してください。"
        )
    intervals = []
    last = 0
    for row in [brief, *guides]:
        if not isinstance(row, dict) or (
            row is not brief and row.keys() - {"start", "end", "focus", "angle"}
        ):
            raise ValueError("担当者は区間に start、end、focus、angle を指定できます。")
        if row.get("focus", "auto") not in _FOCUS:
            raise ValueError("担当者は focus に auto、full、feet、arms、face のいずれかを指定してください。")
        if "angle" in row and not _numeric(row["angle"], -180, 180):
            raise ValueError(
                "担当者は固定する撮影方向 angle を −180 度から 180 度までの範囲で指定してください。"
            )
        if row is brief:
            continue
        a, b = row.get("start"), row.get("end")
        if not (_numeric(a, last, end) and _numeric(b, a, end) and b > a):
            raise ValueError("担当者は guides に曲内で重ならない区間を開始拍の順に指定してください。")
        if a > last:
            intervals.append((last, a, brief))
        intervals.append((a, b, {**brief, **row}))
        last = b
    if last < end:
        intervals.append((last, end, brief))
    return _PACES[pace], intervals


class _Dance:
    """解析処理は身長で正規化した位置から、部位の動きとカットを避けたい時刻を計算します。"""

    def __init__(self, motion):
        self.plan = motion["plan"]
        self.beat = np.asarray(motion["beat"])
        self.end = len(self.plan["score"]["times"]) - 1
        self.h = motion["rig"]["height"]
        self.fps = motion["fps"]
        self.n = motion["frames"]
        positions = {name: np.asarray(value) for name, value in motion["positions"].items()}
        self.motion = {**motion, "positions": positions, "beat": self.beat}
        p = self.p = {name: value / self.h for name, value in positions.items()}
        required = {"head", "pelvis", "face"}
        for side in "lr":
            required.update(
                side + "_" + part
                for part in ("upper_arm", "forearm", "hand", "tip", "thigh", "shin", "foot", "ball", "heel")
            )
        if required - p.keys():
            raise ValueError("担当者は両手の指先、足先、顔の位置を含むモーションを再生成してください。")
        self.approximate = "look" not in p
        forward = p.get("look", p["face"]) - p["head"]
        if self.approximate:
            forward[:, 2] = 0.0
        self.look = _unit(forward)
        self.hold = np.zeros(self.n, bool)
        self.action = np.zeros(self.n, bool)
        self.emphasis = np.zeros(self.n)
        for row in self.plan["hands"]:
            b = row["beat"]
            if row.get("hold", 0) >= 0.12:
                self.hold[self.index(b) : self.index(b + row["hold"])] = True
            if row.get("accent"):
                self.emphasis[self.index(b - 0.25) : self.index(b + 0.25)] = 1
        for row in self.plan["score"].get("accents", []):
            b = row["beat"]
            self.emphasis[self.index(b - 0.25) : self.index(b + 0.25)] = 1
        for row in self.plan.get("spins", []):
            a = row["beat"]
            self.action[self.index(a - 0.15) : self.index(a + row.get("duration", 2.5) + 0.15)] = True
        for row in self.plan.get("jumps", []):
            b = row["beat"]
            self.action[self.index(b - row.get("air", 0.34) - 0.2) : self.index(b + 0.2)] = True
        self.kick, self.reach, self.velocity = {}, {}, {}
        for side, other in (("l", "r"), ("r", "l")):
            foot = p[side + "_foot"]
            direction = p[side + "_ball"] - p[side + "_thigh"]
            direction[:, 2] = 0
            rise = foot[:, 2] - np.quantile(foot[:, 2], 0.1)
            flying = ~np.asarray(motion["contact"][side], bool) & np.asarray(motion["contact"][other], bool)
            active = flying & ~self.action & (rise > 0.04) & (_length(direction) > 0.15)
            self.kick[side] = np.where(active, rise * _length(direction), 0.0)
            self.reach[side] = _unit(direction)
            for key in ("tip", "ball"):
                v = p[side + "_" + key] - p["pelvis"]
                self.velocity[side + key] = gaussian_filter1d(
                    np.gradient(v, axis=0) * self.fps, 0.045 * self.fps, axis=0
                )
        self.arm = sum(_length(self.velocity[s + "tip"]) for s in "lr") * 0.5
        self.leg = sum(_length(self.velocity[s + "ball"]) for s in "lr") * 0.5
        self.speed = self.arm + self.leg
        self.acceleration = np.gradient(self.speed) * self.fps
        self.travel = np.gradient(p["pelvis"], axis=0) * self.fps
        self.accent = self.hold.astype(float) + self.emphasis

    def index(self, beat):
        return int(np.searchsorted(self.beat, beat - 1.0e-7))

    def windows(self, brief):
        target, spans = _directions(brief, self.end)
        rows = []
        for a, b, guide in spans:
            stops = self._cuts(a, b, target)
            for start, stop in pairwise(stops):
                i, j = self.index(start), self.index(stop) if stop < self.end else self.n
                if j <= i:
                    raise ValueError(
                        "担当者は各撮影区間に 1 フレーム以上含まれるように開始拍と終了拍を調整してください。"
                    )
                sl = slice(i, j)
                focus = guide.get("focus", "auto")
                mode = {"auto": "full", "feet": "full", "full": "full", "arms": "medium", "face": "portrait"}[
                    focus
                ]
                if (
                    focus == "auto"
                    and not self.action[sl].any()
                    and not any(x[sl].any() for x in self.kick.values())
                    and np.percentile(self.leg[sl], 85) < 0.31
                    and np.percentile(_length(self.travel[sl]), 85) < 0.32
                ):
                    mode = "medium"
                rows.append((start, sl, focus, mode, guide.get("angle")))
        return rows

    def _cuts(self, a, b, target):
        # 処理は半拍ごとの候補を比較し、直前のカットからの長さと動作の途中で切る負担を合計します。
        grid = np.arange(np.floor(2 * a) + 1, np.ceil(2 * b)) * 0.5
        ids = np.searchsorted(self.beat, grid - 1e-7)
        ok = (ids > self.index(a)) & (ids < self.index(b))
        ids = np.clip(ids, 0, self.n - 1)
        ok &= ~(self.action[ids] | self.hold[ids] | (self.kick["l"][ids] + self.kick["r"][ids] > 0))
        knots = np.r_[a, grid[ok], b]
        frame = np.minimum(np.searchsorted(self.beat, knots - 1.0e-7), self.n - 1)
        speed = self.speed[frame]
        change = self.acceleration[frame]
        strength = np.minimum(speed / 2.0, 1.0)
        costs = 0.55 * strength + 0.24 * np.minimum(np.abs(change) / 9.0, 1.0) - 0.3 * self.emphasis[frame]
        costs += 0.23 * (knots % 1 != 0) - 0.23 * (knots % 4 == 0)
        boundaries = [x["start"] for x in self.plan["phrases"]]
        costs -= 0.35 * np.isin(knots, boundaries)
        costs[-1] = 0.0
        dp = np.full(len(knots), np.inf)
        parents = np.zeros(len(knots), int)
        dp[0] = 0.0
        for i in range(1, len(knots)):
            start = max(0, np.searchsorted(knots, knots[i] - target * 2) - 1)
            lengths = knots[i] - knots[start:i]
            penalty = 2.1 * ((lengths - target) / target) ** 2
            penalty += 2.0 * (lengths < 0.5 * target)
            penalty += 4.0 * ((frame[i] - frame[start:i]) < self.fps * 0.6)
            options = dp[start:i] + penalty
            best = int(options.argmin())
            parents[i] = start + best
            dp[i] = options[best] + costs[i]
        selected = [b]
        i = len(knots) - 1
        while i:
            i = parents[i]
            selected.append(float(knots[i]))
        return selected[::-1]


def _track(dance, shots, width, height):
    source = dance.motion
    if shots is not None:
        source = {**source, "plan": {**dance.plan, "shots": shots}}
    return camera_track(source, width, height)


def _axes(dance, track):
    center = track["center"] / dance.h
    delta = (track["eye"] - track["center"]) / dance.h
    along = _unit(delta)
    right = _unit(np.column_stack([-along[:, 1], along[:, 0], np.zeros(dance.n)]))
    return center, along, right, np.cross(along, right), _length(delta)


def _fit(dance, shots, rows, width, height):
    """処理はカット全体で必要な手足の範囲と奥行きを使って中心と撮影距離を選びます。"""
    track = _track(dance, shots, width, height)
    center, along, right, up, _ = _axes(dance, track)
    aspect = width / height
    modes = np.empty(dance.n, int)
    for _, sl, _, mode, _ in rows:
        modes[sl] = {"portrait": 0, "medium": 1, "full": 2}[mode]
    left, bottom = np.full((2, dance.n), np.inf)
    top, far = np.full((2, dance.n), -np.inf)
    pads = {"head": (0.158, 0), "face": (0.082, 0), "pelvis": (0.105, 2)}
    for side in "lr":
        pads.update(
            {
                side + "_" + k: (r, level)
                for k, r, level in (
                    ("upper_arm", 0.06, 1),
                    ("forearm", 0.06, 1),
                    ("hand", 0.073, 1),
                    ("tip", 0.045, 1),
                    ("heel", 0.04, 2),
                    ("ball", 0.05, 2),
                    ("foot", 0.05, 2),
                    ("shin", 0.05, 2),
                    ("thigh", 0.06, 2),
                )
            }
        )
    for part, (pad, minimum) in pads.items():
        diff = dance.p[part] - center
        x, y, z = _dot(diff, right), _dot(diff, up), _dot(diff, along) / (_RATIO * 2.0)
        active = modes >= minimum
        np.minimum(left, x - pad - aspect * z, out=left, where=active)
        np.maximum(far, x + pad + aspect * z, out=far, where=active)
        np.minimum(bottom, y - pad - z, out=bottom, where=active)
        np.maximum(top, y + pad + z, out=top, where=active)
    for shot, (_, sl, _, mode, _) in zip(shots, rows):
        x0, x1 = left[sl].min(), far[sl].max()
        y0, y1 = bottom[sl].min(), top[sl].max()
        offset = np.clip((x0 + x1) * 0.5, -0.30, 0.30)
        dy = (y0 + y1) * 0.5
        level = np.clip(shot["center"] + dy / up[sl, 2].mean(), 0.2, 1.15)
        correction = level - shot["center"]
        xspan = max(x1 - offset, offset - x0) / aspect
        yspan = max(y1 - correction, correction - y0)
        span = max(2.08 * max(xspan, yspan), {"full": 1.07, "medium": 0.62, "portrait": 0.44}[mode])
        shot.update(
            center=round(float(level), 4),
            offset=round(float(offset), 4),
            span=round(float(np.clip(span, 0.26, 5.0)), 4),
            protect=True,
        )
    return _track(dance, shots, width, height)


def _segment(point, a, b):
    delta = b - a
    t = np.clip(_dot(point - a, delta) / np.maximum(_dot(delta, delta), 1.0e-10), 0.0, 1.0)
    return _length(point - a - t[:, None] * delta)


def _behind_body(screen, depth, span):
    """処理は胴と太ももを幅のある線分として扱い、手がその奥にある時刻を推定します。"""

    def torso(part):
        a, b = "l_" + part, "r_" + part
        radius = np.maximum(0.065, 0.46 * _length(screen[a] - screen[b]) * span)
        return (screen[a] + screen[b]) * 0.5, (depth[a] + depth[b]) * 0.5, radius

    def leg(part, radius):
        return screen[part], depth[part], radius

    pairs = [(torso("thigh"), torso("upper_arm"))]
    for side in "lr":
        pairs.append((leg(side + "_thigh", 0.067), leg(side + "_shin", 0.044)))
    blocked = np.zeros(len(span), bool)
    for (a, za, ra), (b, zb, rb) in pairs:
        axis = b - a
        scales = np.maximum(_dot(axis, axis), 1.0e-9)
        for key in ("l_hand", "r_hand", "l_tip", "r_tip"):
            v = screen[key] - a
            t = np.clip(_dot(v, axis) / scales, 0.0, 1.0)
            offset = _length(v - t[:, None] * axis) * span
            blocked |= (depth[key] > za + t * (zb - za) + 0.015) & (offset < ra + t * (rb - ra))
    return blocked


class _Projection:
    def __init__(self, dance, track, width, height):
        self.dance = dance
        self.track = track
        center, along, right, up, distance = _axes(dance, track)
        screen = {}
        depths = {}
        visible = {}
        aspect = width / height
        for name, point in dance.p.items():
            if name not in {"face", "head", "pelvis"} and name.split("_", 1)[-1] not in (
                "upper_arm",
                "forearm",
                "hand",
                "tip",
                "heel",
                "ball",
                "foot",
                "thigh",
                "shin",
            ):
                continue
            d = point - center
            z = distance - _dot(d, along)
            xy = np.column_stack([_dot(d, right), _dot(d, up)]) * _RATIO / np.maximum(z[:, None], 1.0e-6)
            if "optics" in track:
                xy = xy / track["optics"][:, 2:] - track["optics"][:, :2]
            screen[name] = xy
            depths[name] = z
            visible[name] = (z > 0) & (np.abs(xy[:, 0]) <= aspect * 0.5) & (np.abs(xy[:, 1]) <= 0.5)
        self.right = right
        self.span = distance / _RATIO
        if "optics" in track:
            self.span *= track["optics"][:, 2]
        ray = _unit(track["eye"] / dance.h - dance.p["head"])
        self.direction = _dot(dance.look, ray)
        self.near = np.zeros(dance.n, bool)
        self.full = np.zeros(dance.n, bool)
        self.close = np.zeros(dance.n, bool)
        for item in track["shots"]:
            a, b = item["frames"]
            self.full[a - 1 : b] = item["mode"] == "full"
            self.close[a - 1 : b] = item["mode"] == "portrait"
            for x, y in item["near_face"]:
                self.near[x - 1 : y] = True
        hands = np.logical_and.reduce(
            [visible[s + "_" + key] for s in "lr" for key in ("hand", "tip", "forearm")]
        )
        feet = np.logical_and.reduce([visible[s + "_" + key] for s in "lr" for key in ("ball", "heel")])
        arms = hands & visible["l_upper_arm"] & visible["r_upper_arm"]
        legs = (
            feet
            & visible["pelvis"]
            & np.logical_and.reduce(
                [visible[s + "_" + key] for s in "lr" for key in ("foot", "thigh", "shin")]
            )
        )
        self.clipped = ~(visible["face"] & visible["head"] & (self.close | arms) & (~self.full | legs))
        self.arm = np.zeros(dance.n)
        self.leg = np.zeros(dance.n)
        self.kick = np.zeros(dance.n)
        self.importance = np.zeros(dance.n)
        separation = np.full(dance.n, np.inf)
        torso_clear = np.zeros(dance.n)
        for side, other in (("l", "r"), ("r", "l")):
            hand = screen[side + "_hand"]
            wrist = screen[other + "_hand"]
            forearm = screen[other + "_forearm"]
            separation = np.minimum(separation, _segment(hand, wrist, forearm) * self.span)
            torso_clear += (
                np.minimum(1.0, _segment(hand, screen["head"], screen["pelvis"]) * self.span / 0.15) * 0.5
            )
            for key, target in (("tip", self.arm), ("ball", self.leg)):
                velocity = dance.velocity[side + key]
                target += np.hypot(_dot(velocity, right), _dot(velocity, up)) * 0.5
            weight = dance.kick[side]
            self.kick += np.abs(_dot(dance.reach[side], right)) * weight * feet
            self.importance += weight
        self.hand_clear = (separation > 0.067) & hands
        self.hidden = _behind_body(screen, depths, self.span) & hands
        self.silhouette = torso_clear * hands
        self.feet_clear = (_length(screen["l_ball"] - screen["r_ball"]) * self.span > 0.09) & feet

    def summary(self):
        cuts = [s["frames"][0] - 1 for s in self.track["shots"][1:]]
        wk = self.importance.sum()
        return {
            "shot_count": len(cuts) + 1,
            "full_share": round(float(self.full.mean()), 4),
            "near_face_frames": int(self.near.sum()),
            "clipped_frames": int(self.clipped.sum()),
            "facing_share": round(float(np.mean(self.direction > 0.0)), 4),
            "hand_separation": round(float(self.hand_clear.mean()), 4),
            "behind_body_frames": int(self.hidden.sum()),
            "kick_projection": round(float(self.kick.sum() / wk), 4) if wk > 0 else None,
            "cuts_on_hold": int(self.dance.hold[cuts].sum()),
            "cuts_in_action": int(self.dance.action[cuts].sum()),
        }

    def score(self, sl, focus, mode, dynamic=True):
        dance = self.dance
        near = self.near[sl]
        clip = self.clipped[sl]
        face = self.direction[sl]
        # 方向の候補を順位付けする値は、ダンスの良さを表す採点値ではありません。
        safety = -20.0 * clip.mean() - 2.0 * clip.any()
        if np.min(self.track["eye"][sl, 2]) < 0.12 * dance.h:
            safety -= 20.0
        # 処理は顔の前を短時間で通る場合と、顔に重なり続ける場合の両方を検査します。
        safety -= min(1.8, 10.0 * near.mean() + 0.72 * near.any() + 4.5 * near.sum() / dance.fps)
        safety -= 2.0 * near.mean()
        # 処理は背面に回って顔の遮蔽を数えずに済ませる候補を低く評価します。
        look = 3.25 * np.mean(face > 0.0) + 0.95 * np.average(face, weights=1.0 + dance.accent[sl])
        if mode == "portrait":
            return float(safety + look * 2.0 - 0.3 * self.span[sl].mean())
        focus_arm = 1.7 if focus == "arms" else 1.0
        focus_leg = 1.9 if focus == "feet" else 1.0

        def motion(projected, speed):
            part = projected[sl]
            total = speed[sl]
            if dynamic:
                return part.sum() / max(0.001, total.sum())
            return (part / np.maximum(0.001, total)).mean()

        arms = (
            1.5 * motion(self.arm, dance.arm) + self.hand_clear[sl].mean() + 0.55 * self.silhouette[sl].mean()
        )
        arms -= min(0.45, 1.5 * np.sum(~self.hand_clear[sl]) / dance.fps)
        arms -= 2.4 * self.hidden[sl].mean()
        legs = 0.0
        if mode == "full":
            legs = 0.85 * motion(self.leg, dance.leg) + 0.65 * self.feet_clear[sl].mean()
            weight = self.importance[sl].sum()
            if weight > 0.0:
                legs += 2.25 * self.kick[sl].sum() / weight
        return float(safety + look + focus_arm * arms + focus_leg * legs - 0.65 * self.span[sl].mean())


_ANGLES = (0.0, -18.0, 18.0, -36.0, 36.0, -55.0, 55.0, -72.0, 72.0)


def _options(dance, rows):
    options = []
    for i, (beat, sl, _, mode, lock) in enumerate(rows):
        direction = np.average(dance.look[sl], axis=0, weights=1.0 + dance.accent[sl])
        heading = float(np.degrees(np.arctan2(direction[0], -direction[1])))
        angles = list(_ANGLES) + [heading, heading + 35, heading - 35]
        choices = []
        for a in angles:
            yaw = round((a + 180.0) % 360.0 - 180.0, 2)
            if lock is not None:
                angle = lock
            elif abs(yaw) <= 171 and not dance.action[sl].any():
                step = 4 if i % 2 == 0 else -4
                angle = [round(yaw - step, 2), round(yaw + step, 2)]
            else:
                angle = yaw
            level = {"full": 0.53, "medium": 0.70, "portrait": 0.84}[mode]
            choices.append(
                {
                    "beat": beat,
                    "mode": mode,
                    "angle": angle,
                    "center": level,
                    "protect": False,
                    "tilt": -2.0 if mode == "full" and dance.action[sl].any() else 0.0,
                }
            )
        options.append(choices)
    if all(row[-1] is not None for row in rows):
        return [[choices[0] for choices in options]]
    return [[dict(shot) for shot in group] for group in zip(*options)]


def _endpoints(shot):
    angle = shot["angle"]
    return angle if isinstance(angle, list) else (angle, angle)


def _connect(dance, rows, groups, scores):
    """処理は隣のカットとの角度差と移動方向を調べ、候補列全体を最適化します。"""
    previous = scores[0]
    parents = []
    for index in range(1, len(rows)):
        start = rows[index][1].start
        a = np.array([_endpoints(group[index - 1])[1] for group in groups])[:, None]
        b = np.array([_endpoints(group[index])[0] for group in groups])[None, :]
        delta = np.abs((b - a + 180) % 360 - 180)
        cost = 0.75 * np.square(np.maximum(0.0, (delta - 60.0) / 60.0))
        if rows[index - 1][3] == rows[index][3]:
            cost += 0.28 * np.maximum(0.0, 1.0 - delta / 25.0)
        v = dance.travel[start]

        def direction(yaw, v=v):
            r = np.deg2rad(yaw)
            return v[0] * np.cos(r) + v[1] * np.sin(r)

        cost += 0.55 * (direction(a) * direction(b) < -0.025)
        path = previous[:, None] - cost
        parents.append(path.argmax(axis=0))
        previous = scores[index] + path.max(axis=0)
    ids = [int(previous.argmax())]
    for prev in reversed(parents):
        ids.append(int(prev[ids[-1]]))
    return [groups[choice][i] for i, choice in enumerate(reversed(ids))]


def _choose(dance, rows, width, height, *, dynamic=True, adjust_tilt=True):
    groups = _options(dance, rows)
    initial = [[dict(shot) for shot in group] for group in groups]
    scores, refine = [], []

    def evaluate(shots):
        track = _fit(dance, shots, rows, width, height)
        view = _Projection(dance, track, width, height)
        scores.append([view.score(sl, focus, mode, dynamic) for _, sl, focus, mode, _ in rows])
        refine.append(
            [
                view.near[sl].any()
                or np.min(track["eye"][sl, 2]) < 0.12 * dance.h
                or (
                    mode != "portrait"
                    and (view.hidden[sl].mean() > 0.08 or view.hand_clear[sl].mean() < 0.92)
                )
                for _, sl, _, mode, _ in rows
            ]
        )

    for shots in groups:
        evaluate(shots)
    if adjust_tilt:
        # 処理は顔と手の重なりや胴と手の重なりが疑われるときに、高さと方向を細かく変えて比較します。
        rank = np.argsort(-np.asarray(scores), axis=0, kind="stable")
        for indices in rank[:2]:
            if not any(refine[k][i] for i, k in enumerate(indices)):
                continue
            for tilt, yaw in (
                (7, 0),
                (12, 0),
                (-7, 0),
                (2, -12),
                (2, 12),
                (7, 6),
                (7, -6),
                (-7, 9),
                (-7, -9),
            ):
                alternatives = []
                for i, k in enumerate(indices):
                    shot = dict(initial[k][i])
                    if refine[k][i]:
                        shot["tilt"] = tilt
                        if yaw and rows[i][-1] is None:
                            a, b = _endpoints(shot)
                            if max(abs(a + yaw), abs(b + yaw)) <= 180:
                                shot["angle"] = a + yaw if a == b else [a + yaw, b + yaw]
                    alternatives.append(shot)
                groups.append(alternatives)
                evaluate(alternatives)
    return _connect(dance, rows, groups, np.asarray(scores).T)


def _details(view, rows):
    records = []
    for report, (_, sl, focus, mode, lock) in zip(view.track["shots"], rows):
        if focus == "manual":
            reason = "担当者が撮影計画を編集したため、処理は現在の設定で画面上の位置を再検査しました。"
        elif lock is not None:
            reason = "提案器は担当者が指定した方向を維持しました。"
        elif mode == "portrait":
            reason = "提案器は顔の向きと顔の前を通る手の位置を優先しました。"
        elif mode == "medium":
            reason = "提案器は手先と両肘の移動範囲を調べ、腕を映す構図を選びました。"
        elif view.dance.action[sl].any():
            reason = "提案器は旋回または跳躍の前後を含め、全身を映す構図を選びました。"
        elif view.importance[sl].sum() > 0.0:
            reason = "提案器は片脚を持ち上げたときに、腰と足先が左右に離れて見える方向を重視しました。"
        else:
            reason = "提案器は全身の範囲、手足の軌跡、顔の向きを比較しました。"

        def runs(mask, sl=sl):
            edges = np.flatnonzero(np.diff(np.r_[False, mask[sl], False])).reshape(-1, 2)
            return [[int(x + sl.start + 1), int(y + sl.start)] for x, y in edges]

        records.append(
            {
                "frames": report["frames"],
                "beats": report["beats"],
                "focus": focus,
                "near_face": report["near_face"],
                "near_face_parts": report["near_face_parts"],
                "clipped_frames": int(view.clipped[sl].sum()),
                "clipped": runs(view.clipped),
                "behind_body": runs(view.hidden),
                "facing_share": round(float(np.mean(view.direction[sl] > 0)), 4),
                "reason": reason,
            }
        )
    return records


def design_shots(motion, width=1280, height=720, *, brief=None):
    """処理は検証済みの動作と演出指示から、元の動作へ適用できる撮影計画を返します。"""
    _dimensions(width, height)
    dance = _Dance(validate_motion(motion))
    rows = dance.windows(brief)
    shots = _choose(dance, rows, width, height)
    return _report(motion, dance, shots, rows, width, height)


def _report(motion, dance, shots, rows, width, height):
    before = _Projection(dance, _track(dance, None, width, height), width, height).summary()
    projected = _Projection(dance, _track(dance, shots, width, height), width, height)
    after = projected.summary()
    warnings = [
        "提案器は関節の代表点を投影します。担当者は髪、衣装、指先の見切れと顔の遮蔽を実際の映像で確認してください。"
    ]
    if rows is None:
        rows = [
            (shot["beat"], slice(record["frames"][0] - 1, record["frames"][1]), "manual", shot["mode"], None)
            for shot, record in zip(shots, projected.track["shots"])
        ]
        warnings.append(
            "処理は編集後の撮影計画から測定値を再計算しました。担当者は撮影方向と切り替え時刻を確認してください。"
        )
    if dance.approximate:
        warnings.append(
            "提案器は頭と顔の水平位置から向きを推定しました。担当者は顔が見える区間を映像で確認してください。"
        )
    if after["near_face_frames"]:
        warnings.append(
            "担当者は decisions の near_face にある時点で、前腕や指が目元を隠すかを確認してください。"
        )
    if after["clipped_frames"]:
        warnings.append("担当者は画面外に出る時点のカットで span を広げ、再検査してください。")
    if after["behind_body_frames"]:
        warnings.append(
            "担当者は decisions の behind_body の区間で、胴や太ももが手を隠すかを映像で確認してください。"
        )
    if np.min(projected.track["eye"][:, 2]) < 0.12 * dance.h:
        warnings.append(
            "カメラが床の近くまで下がります。担当者は tilt を大きくし、床と衣装の映り方を再確認してください。"
        )
    if after["cuts_on_hold"] or after["cuts_in_action"]:
        warnings.append(
            "撮影の切り替えが静止、旋回または跳躍に重なります。担当者は shots の開始拍を確認してください。"
        )
    if after["facing_share"] < before["facing_share"]:
        warnings.append(
            "顔がカメラの方を向く時間が減りました。担当者は横顔や背面を映す意図があるかを確認してください。"
        )
    if after["hand_separation"] < before["hand_separation"]:
        warnings.append(
            "両手と前腕が離れて映る時間が減りました。担当者は両手の重なりや画面外の手が演出意図に合うかを確認してください。"
        )
    if after["kick_projection"] is not None and after["kick_projection"] < before["kick_projection"]:
        warnings.append(
            "持ち上げた足先と股関節の横の間隔が狭まりました。担当者は脚を伸ばす方向とカメラの位置を確認してください。"
        )
    return {
        "schema": _SCHEMA,
        "motion_id": motion_id(motion),
        "width": width,
        "height": height,
        "shots": shots,
        "before": before,
        "after": after,
        "warnings": warnings,
        "decisions": _details(projected, rows),
    }


def _verified(motion, proposal):
    validate_motion(motion)
    if (
        not isinstance(proposal, dict)
        or proposal.get("schema") != _SCHEMA
        or proposal.get("motion_id") != motion_id(motion)
    ):
        raise ValueError("担当者はこの動作から作成した astra.shot-design/1 の撮影計画を指定してください。")
    _dimensions(proposal.get("width"), proposal.get("height"))
    shots = validate_shots(proposal.get("shots"), len(motion["plan"]["score"]["times"]) - 1)
    if not shots:
        raise ValueError("担当者は撮影計画に 0 拍から始まるカットを一つ以上指定してください。")
    for shot in shots:
        unknown = shot.keys() - {"beat", "mode", "protect", "follow", "required", "margin_px", "frame_adjust", "shift_window", *AXES}
        if unknown:
            raise ValueError(
                f"撮影処理は {', '.join(sorted(map(str, unknown)))} を使用しません。担当者は shots の項目名を確認してください。"
            )
    return shots


def assess_shots(motion, proposal):
    """処理は手で変更した撮影計画についても、適用後の投影結果を計算し直します。"""
    shots = _verified(motion, proposal)
    dance = _Dance(motion)
    width, height = proposal["width"], proposal["height"]
    return _Projection(dance, _track(dance, shots, width, height), width, height).summary()


def reassess_shots(motion, proposal):
    """処理は編集後のカットから測定値と注意点を再計算し、編集前の採用理由を破棄します。"""
    shots = deepcopy(_verified(motion, proposal))
    return _report(motion, _Dance(motion), shots, None, proposal["width"], proposal["height"])


def apply_shots(motion, proposal):
    """処理は撮影指示と計画の識別値だけを更新した、新しいモーションを返します。"""
    shots = _verified(motion, proposal)
    result = deepcopy(motion)
    result["plan"]["shots"] = deepcopy(shots)
    result["plan_id"] = fingerprint(result["plan"])
    camera_track(result, proposal["width"], proposal["height"])
    return validate_motion(result)
