"""診断図は同じ画角で手先の履歴、姿勢、接地予定と骨盤の位置を比較します。"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from itertools import pairwise
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rig import NEEDED

_VIEW = {"front": 0, "three": 32, "side": 90, "back": 180}
_STAGE = "#0D1723"
_PANEL = "#142232"
_RULE = "#324456"
_TEXT = "#EFF6FA"
_HINT = "#A7BACC"
_GOLD = "#FFDB77"
_COLOR = {"l": "#56E3D2", "r": "#FF9771"}
_HEADER = 80
_FOOTER = 168


def support_geometry(positions, contact, pivot=None):
    """処理は足底の中点、支持線分の最近点、骨盤との水平距離、平均脚長を返します。"""

    def xy(name):
        return np.asarray(positions[name], dtype=float)[:, :2]

    def length(side, a, b):
        delta = np.subtract(
            positions[f"{side}_{a}"], positions[f"{side}_{b}"], dtype=float
        )
        return np.linalg.norm(delta, axis=1)

    leg = float(
        np.mean(
            [
                np.median(length(s, "thigh", "shin") + length(s, "shin", "foot"))
                for s in "lr"
            ]
        )
    )
    if not math.isfinite(leg) or leg <= 0:
        raise ValueError(
            "脚長を計算できません。担当者は股関節、膝と足首の対応を確認してください。"
        )
    centers = {s: (xy(s + "_heel") + xy(s + "_ball")) / 2 for s in "lr"}
    for s,mode in (pivot or {}).items():
        mode=np.asarray(mode)
        centers[s][mode>0]=xy(s+"_ball")[mode>0]
        centers[s][mode<0]=xy(s+"_heel")[mode<0]
    l_on, r_on = (np.asarray(contact[s], dtype=bool)[:, None] for s in "lr")
    pelvis = xy("pelvis")
    a, b = centers["l"], centers["r"]
    segment = b - a
    denom = np.sum(segment * segment, axis=1, keepdims=True)
    dot = np.sum((pelvis - a) * segment, axis=1, keepdims=True)
    t = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    # 片脚支持のフレームでは、処理は支持線分を一つの点として扱います。
    nearest = np.where(
        l_on & r_on,
        a + np.clip(t, 0, 1) * segment,
        np.where(l_on, a, np.where(r_on, b, np.nan)),
    )
    return centers, nearest, np.linalg.norm(pelvis - nearest, axis=1), leg


def _channels(motion):
    if not isinstance(motion, dict) or motion.get("schema") != "astra.motion/1":
        raise ValueError(
            "担当者は generate-motion が出力した astra.motion/1 を指定してください。"
        )
    n, fps = motion.get("frames"), motion.get("fps")
    if not all(_positive_int(v) for v in (n, fps)):
        raise ValueError("担当者は frames と fps に正の整数を指定してください。")

    def series(source, key, shape):
        try:
            a = np.asarray(source[key], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"担当者は {key} の数値列を確認してください。") from exc
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(
                f"担当者は {key} に形状が {shape} の有限な数値列を指定してください。"
            )
        return a

    beats = series(motion, "beat", (n,))
    pos = {
        key: series(motion.get("positions"), key, (n, 3))
        for key in (*NEEDED, "l_heel", "l_ball", "r_heel", "r_ball")
    }
    if all(s + "_tip" in motion["positions"] for s in "lr"):
        for s in "lr":
            pos[s + "_tip"] = series(motion["positions"], s + "_tip", (n, 3))
    contact = {s: series(motion.get("contact"), s, (n,)) for s in "lr"}
    if not all(np.isin(a, [0, 1]).all() for a in contact.values()):
        raise ValueError(
            "担当者は contact の左右の列に各フレームの接地予定を 0 か 1 で指定してください。"
        )
    try:
        score = motion["plan"]["score"]
        sections = score["sections"]
        ends = [s["end"] for s in sections]
        valid = (
            _positive_int(score["meter"])
            and all(_positive_int(v) for v in ends)
            and all(a < b for a, b in pairwise(ends))
            and all(
                isinstance(s["name"], str) and isinstance(s["role"], str)
                for s in sections
            )
            and np.all(np.diff(beats) >= 0)
            and 0 <= beats[0] <= beats[-1] <= ends[-1]
            and 0 <= score["times"][0] < float("inf")
        )
    except (KeyError, TypeError, IndexError):
        valid = False
    if not valid:
        raise ValueError(
            "担当者は plan.score の小節、区間の境界と beat の昇順を確認してください。"
        )
    return pos, contact, beats, score


def _positive_int(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


@lru_cache(maxsize=96)
def _font(size, japanese=False):
    windows = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    if japanese:
        candidates = (
            windows / "meiryob.ttc",
            windows / "YuGothB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        )
    else:
        candidates = (
            windows / "seguisb.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        )
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return None if japanese else ImageFont.load_default(size=size)


class _Ink:
    """描画処理は短辺を基準に座標を拡大し、文字、線幅と記号の大きさを揃えます。"""

    def __init__(self, image, unit):
        self.d = ImageDraw.Draw(image)
        self.u = unit

    def xy(self, p):
        return round(p[0] * self.u), round(p[1] * self.u)

    def line(self, a, b, width, color):
        self.d.line(
            [self.xy(a), self.xy(b)], fill=color, width=max(1, round(width * self.u))
        )

    def dot(self, p, radius, color, diamond=False):
        x, y = self.xy(p)
        r = max(1, round(radius * self.u))
        if diamond:
            self.d.polygon([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], fill=color)
        else:
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def box(self, a, b, color):
        self.d.rectangle([self.xy(a), self.xy(b)], fill=color)

    def label(
        self,
        x,
        y,
        text,
        size=16,
        color=_TEXT,
        anchor="lm",
        max_width=None,
        *,
        shrink=False,
    ):
        font_size = max(1, round(size * self.u))
        font = _font(font_size, not text.isascii()) or _font(font_size)
        if max_width and font.getlength(text) > max_width * self.u:
            if shrink:
                font = _font(
                    max(1, int(font_size * max_width * self.u / font.getlength(text)))
                )
            else:
                lo, hi = 0, len(text)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if font.getlength(text[:mid] + "...") <= max_width * self.u:
                        lo = mid
                    else:
                        hi = mid - 1
                text = text[:lo] + "..."
        self.d.text(self.xy((x, y)), text, font=font, fill=color, anchor=anchor)

    def marker(self, p, s):
        r = 18 if s == "r" else 14
        self.dot(p, r + 2, _STAGE, s == "r")
        self.dot(p, r, _COLOR[s], s == "r")
        self.label(*p[:2], s.upper(), 17, _STAGE, "mm")


class _Camera:
    """カメラは全フレームと全方位に同じ倍率を使い、床の原点を固定します。"""

    def __init__(self, pos, view, w, h, height):
        theta = math.radians(_VIEW[view])
        c, s = math.cos(theta), math.sin(theta)
        tilt = math.radians(8)
        ct, st = math.cos(tilt), math.sin(tilt)
        self.basis = np.array(
            [[c, s, 0], [st * s, -st * c, -ct], [ct * s, -ct * c, st]]
        )
        lo = np.min([a.min(axis=0) for a in pos.values()], axis=0)
        hi = np.max([a.max(axis=0) for a in pos.values()], axis=0)
        self.origin = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
        self.radius = max(
            np.linalg.norm(a[:, :2] - self.origin[:2], axis=1).max()
            for a in pos.values()
        )
        self.height = height if height > 0 else np.max(hi - lo)
        if not math.isfinite(self.height) or self.height <= 0:
            raise ValueError(
                "担当者は rig.height と各関節の座標からモデルの寸法を確認してください。"
            )
        low, high = (
            min(0, lo[2]),
            max(hi[2], pos["head"][:, 2].max() + 0.11 * self.height),
        )
        self.scale = min(
            (w - 84) / max(0.1 * self.height, 2 * self.radius),
            (h - _HEADER - _FOOTER - 68) / ((high - low) * ct + 2 * self.radius * st),
        )
        self.center = np.array(
            [w / 2, (h + _HEADER - _FOOTER + (high + low) * ct * self.scale) / 2, 0.0]
        )

    def __call__(self, a):
        return (np.asarray(a) - self.origin) @ self.basis.T * self.scale + self.center

    def floor(self, ink, w):
        # 床線の交点は同じ世界座標に留まります。処理は人物の移動に合わせて格子を動かしません。
        step = max(0.2 * self.height, 36 / self.scale)
        radius = self.radius + min(0.45 * self.height, w * 0.45 / self.scale)
        center = np.round(self.origin[:2] / step) * step
        count = math.ceil(radius / step)
        for k in range(-count, count + 1):
            for axis in (0, 1):
                a = np.array([*center, 0.0])
                a[axis] += k * step
                b = a.copy()
                a[1 - axis] -= radius
                b[1 - axis] += radius
                origin = abs(a[axis]) < step * 0.001
                ink.line(
                    self(a),
                    self(b),
                    1.6 if origin else 1,
                    "#385269" if origin else "#203448",
                )
        ink.dot(self([0, 0, 0]), 3, _HINT)


def _trail(ink, points, i, span, color):
    if span <= 0 or i <= 0:
        return
    start = max(0, i - span)
    j = int(start)
    if j >= i:
        return
    prev = points[j] + (start - j) * (points[j + 1] - points[j])
    rgb = bytes.fromhex(color[1:])
    for k in range(j + 1, i + 1):
        strength = 1 - (i - k) / span
        shade = tuple(
            round(a + (b - a) * (0.25 + 0.75 * strength))
            for a, b in zip((13, 23, 35), rgb)
        )
        ink.line(prev, points[k], 2 + 5 * strength, shade)
        ink.dot(points[k], 1 + 2.5 * strength, shade)
        prev = points[k]


def _hand_labels(screen, view):
    """処理は両手の文字が重なる区間だけ、区間の前後を使って文字の向きを補間します。"""
    left, right = (screen[s + "_hand"][:, :2] for s in "lr")
    delta = left - right
    distance = np.linalg.norm(delta, axis=1)
    separated = np.flatnonzero(distance >= 38)
    angle = np.full(len(left), math.pi if view == "back" else 0.0)
    if len(separated):
        heading = np.arctan2(delta[separated, 1], delta[separated, 0])
        angle = np.interp(np.arange(len(left)), separated, np.unwrap(heading))
    vector = np.column_stack((np.cos(angle), np.sin(angle)))
    radius = np.maximum(0, 38 - distance) * (7 / 38) + 19
    offset = np.where((distance < 38)[:, None], vector * radius[:, None] - delta / 2, 0)
    return {"l": left + offset, "r": right - offset}


def _body(ink, camera, screen, i, on, centers, nearest, span, labels):
    p = {k: points[i] for k, points in screen.items()}
    scale = min(1.8, max(0.48, camera.height * camera.scale / 560))
    pelvis = p["pelvis"]
    # 処理は骨盤の高さだけを取り除き、同じ水平位置の床面を示します。
    height = (pelvis - camera.center) @ camera.basis[:, 2]
    floor = pelvis - height * camera.basis[:, 2]
    for t in np.arange(0.0, 1.0, 0.06):
        ink.line(
            floor + t * (pelvis - floor),
            floor + (t + 0.027) * (pelvis - floor),
            1.8,
            "#C8AC65",
        )
    if all(on.values()):
        ink.line(*(camera([*centers[s][i], 0]) for s in "lr"), 5, _TEXT)
    for s in "lr":
        _trail(ink, screen.get(s + "_tip", screen[s + "_hand"]), i, span, _COLOR[s])
    chest = (p["l_upper_arm"] + p["r_upper_arm"]) / 2
    hip = (p["l_thigh"] + p["r_thigh"]) / 2
    head = p["head"]
    pieces = []

    def bone(a, b, width, color):
        pieces.append(((a[2] + b[2]) / 2, a, b, width * scale, color))

    bone(head, chest, 13, _TEXT)
    bone(hip, pelvis, 18, _TEXT)
    bone(pelvis, chest, 21, "#B1C4D5")
    for s in "lr":
        shoulder, elbow, wrist, thigh, knee, ankle, heel, ball = (
            p[f"{s}_{key}"]
            for key in (
                "upper_arm",
                "forearm",
                "hand",
                "thigh",
                "shin",
                "foot",
                "heel",
                "ball",
            )
        )
        color = _COLOR[s]
        bone(chest, shoulder, 15, _TEXT)
        bone(hip, thigh, 16, _TEXT)
        bone(shoulder, elbow, 14, color)
        bone(elbow, wrist, 11, color)
        if s + "_tip" in p:
            bone(wrist, p[s + "_tip"], 8, color)
        bone(thigh, knee, 20, color)
        bone(knee, ankle, 15, color)
        bone(ankle, heel, 9, color)
        bone(ankle, ball, 9, color)
        bone(heel, ball, 10 if on[s] else 5, color)
    head_center = head + [0, -25 * scale, 0]
    pieces.append((head_center[2], head_center, None, 0, _TEXT))
    for _, a, b, width, color in sorted(pieces, key=lambda item: item[0]):
        if b is None:
            ink.dot(a, 31 * scale, _STAGE)
            ink.dot(a, 28 * scale, _TEXT)
            ink.dot(a, 22 * scale, "#273B50")
            continue
        for stroke, fill in ((width + 4, _STAGE), (width, color)):
            ink.line(a, b, stroke, fill)
            for pt in (a, b):
                ink.dot(pt, stroke * 0.5, fill)
        for pt in (a, b):
            ink.dot(pt, 3.5 * scale, _STAGE)
    ink.dot(pelvis, 11 * scale, _STAGE)
    ink.dot(pelvis, 8 * scale, _GOLD)
    if any(on.values()):
        end = camera([*nearest[i], 0])
        ink.line(floor, end, 4, _GOLD)
        ink.dot(end, 5, _TEXT)
    ink.dot(floor, 10, _STAGE)
    ink.dot(floor, 8, _GOLD)
    ink.dot(floor, 4, _STAGE)
    # 処理は手首が重なるときだけ引き出し線で L と R を分けます。
    for s in "lr":
        point = p[s + "_hand"][:2]
        label = labels[s][i]
        if np.linalg.norm(label - point) > 1:
            ink.line(point, label, 6, _STAGE)
            ink.line(point, label, 3, _COLOR[s])
            ink.dot(point, 5, _COLOR[s])
        ink.marker(label, s)


def _map(ink, center, scale, pos, on, i, nearest, gap, leg):
    x, y = center

    def top(point):
        return center + (point[:2] - pos["pelvis"][i, :2]) * [scale, -scale]

    ink.line((x - 66, y), (x + 66, y), 1, _RULE)
    ink.line((x, y - 35), (x, y + 35), 1, _RULE)
    feet = {}
    for s in "lr":
        a, b = (top(pos[s + "_" + k][i]) for k in ("heel", "ball"))
        feet[s] = (a + b) / 2
        for radius, color in (
            (7, _STAGE),
            (5.5, _COLOR[s]),
            (3, _PANEL if not on[s] else _COLOR[s]),
        ):
            ink.line(a, b, radius * 2, color)
            ink.dot(a, radius, color)
            ink.dot(b, radius, color)
    if all(on.values()):
        ink.line(feet["l"], feet["r"], 2, _TEXT)
    if any(on.values()):
        ink.line(center, top(nearest[i]), 3, _GOLD)
        ink.dot(top(nearest[i]), 3, _TEXT)
    ink.dot(center, 7, _STAGE)
    ink.dot(center, 5, _GOLD)
    ink.label(x, y - 55, "TOP  /  PELVIS GAP", 14, _HINT, "mm", 145, shrink=True)
    label = f"{100 * gap[i] / leg:.1f}% LEG" if any(on.values()) else "--"
    ink.label(x, y + 55, label, 20, _GOLD, "mm", 145)


def _timeline(ink, beats, contact, score, i, x, right, y, lead_in):
    meter = score["meter"]
    total = score["sections"][-1]["end"]
    beat = min(beats[i], np.nextafter(float(total), 0.0))
    bar = int(beat) // meter
    size = meter * (2 if meter <= 6 else 1)
    start = (int(beat) // size) * size
    end = min(start + size, total)

    def pos(t):
        return x + (t - start) / (end - start) * (right - x)

    if lead_in:
        ink.label(x - 117, y, "LEAD-IN", 20)
    else:
        ink.label(x - 117, y, f"BAR  {bar + 1:02}", 20, max_width=123, shrink=True)
        ink.label(
            x + 14,
            y,
            f"BEAT  {int(beat) % meter + 1} / {meter}",
            20,
            max_width=right - x - 168,
            shrink=True,
        )
    t0 = max(0, np.searchsorted(beats, start, side="right") - 1)
    t1 = len(beats) if end == total else np.searchsorted(beats, end)
    for row, s in enumerate("lr"):
        top = y + 30 + row * 39
        ink.marker((x - 102, top + 11), s)
        ink.label(
            x - 73,
            top + 11,
            "PLANT" if contact[s][i] else "SWING",
            16,
            _COLOR[s] if contact[s][i] else _HINT,
        )
        ink.box((x, top), (right, top + 22), "#2C3F52")
        data = contact[s][t0:t1]
        if len(data):
            cuts = np.flatnonzero(np.diff(np.r_[0, data, 0])).reshape(-1, 2)
            for a, b in cuts:
                left = beats[t0 + a] if a else start
                stop = beats[t0 + b] if b < len(data) else end
                ink.box((pos(left), top), (pos(stop), top + 22), _COLOR[s])
    step = max(1, math.ceil(23 * (end - start) / (right - x)))
    for n in range(start, end, step):
        X = pos(n)
        ink.line((X, y + 27), (X, y + 95), 3 if n % meter == 0 else 1, _PANEL)
        ink.label(X, y + 115, str(n % meter + 1), 15, _HINT, "mm")
    if not lead_in:
        X = pos(beat)
        ink.line((X, y + 24), (X, y + 96), 5, _STAGE)
        ink.line((X, y + 24), (X, y + 96), 2, _TEXT)
        ink.dot((X, y + 24), 5, _TEXT, True)


def _title(ink, view, score, section, frame, n, fps, left, right):
    s = score["sections"][section]
    name = " ".join(s["name"].split())[:120]
    role = s["role"].upper()
    if not name.isascii() and not _font(max(1, round(22 * ink.u)), True):
        name = role
    angle = _VIEW[view]
    for x, label, text, space in [
        (left, "VIEW  /  FIXED", "32 deg" if view == "three" else view.upper(), 130),
        (left + 153, f"SECTION {section + 1:02}  /  {role}", name, right - left - 474),
        (right - 299, f"TIME  /  {fps} FPS", f"{(frame - 1) / fps:.3f} s", 132),
        (right - 151, "FRAME", f"{frame:03} / {n:03}", 161),
    ]:
        ink.label(x, 22, label, 14, _HINT, max_width=space)
        ink.label(x, 51, text, 22, max_width=space, shrink=x >= right - 299)
    rad = math.radians(angle)
    ink.dot((left + 104, 51), 11, _RULE)
    ink.dot((left + 104, 51), 8, _PANEL)
    ink.dot((left + 104 + 10 * math.sin(rad), 51 + 10 * math.cos(rad)), 4, _GOLD)


def iter_diagrams(motion, frames, *, width=720, height=900, view="front", trail=0.35):
    """処理は指定順で、1 から数えた各フレームの RGB 画像を 1 枚ずつ返します。"""
    if not all(_positive_int(v) for v in (width, height)):
        raise ValueError(
            "担当者は width と height に正の整数の画素数を指定してください。"
        )
    if not isinstance(view, str) or view not in _VIEW:
        raise ValueError(
            "担当者は view に front、three、side、back のいずれかを指定してください。"
        )
    if (
        not isinstance(trail, Real)
        or isinstance(trail, bool)
        or not math.isfinite(trail)
        or trail < 0
    ):
        raise ValueError("担当者は trail に 0 以上の有限な秒数を指定してください。")
    pos, contact, beats, score = _channels(motion)
    n, fps = motion["frames"], motion["fps"]
    centers, nearest, gap, leg = support_geometry(pos, contact,motion.get("pivot"))
    extent = np.max(
        [
            np.max(np.abs(pos[s + "_" + k][:, :2] - pos["pelvis"][:, :2]), axis=0)
            for s in "lr"
            for k in ("heel", "ball")
        ],
        axis=0,
    )
    map_scale = min(61 / max(0.45 * leg, extent[0]), 36 / max(0.25 * leg, extent[1]))
    ratio = min(width, height) / 720
    w, h = width / ratio, height / ratio
    factor = 2 if max(width, height) <= 1440 else 1
    unit = ratio * factor
    background = Image.new("RGB", (width * factor, height * factor), _STAGE)
    ink = _Ink(background, unit)
    camera = _Camera(pos, view, w, h, float(motion.get("rig", {}).get("height", 0)))
    camera.floor(ink, w)
    screen = {k: camera(a) for k, a in pos.items()}
    labels = _hand_labels(screen, view)
    left = 26 + max(0, (w - 1040) / 2)
    right = w - left
    y = h - _FOOTER
    ink.box((0, 0), (w, _HEADER), _PANEL)
    ink.box((0, y), (w, h), _PANEL)
    ink.line((0, y), (w, y), 1, _RULE)
    ink.line((left + 153, y + 17), (left + 153, h - 17), 1, _RULE)
    trail_part = "TIP" if "l_tip" in pos else "WRIST"
    ink.label(
        right,
        y + 26,
        f"{trail_part} TRAIL  {trail:.2f} s",
        15,
        _HINT,
        "rm",
        145,
        shrink=True,
    )
    ink.label(left + 181, y + 141, "CONTACT PLAN", 14, _HINT, "lm", 110, shrink=True)
    ends = np.asarray([s["end"] for s in score["sections"]])
    for f in frames:
        if not _positive_int(f) or f > n:
            raise ValueError(
                f"担当者は frames に 1 から {n} までの整数を指定してください。指定値は {f} です。"
            )
        i = int(f) - 1
        image = background.copy()
        ink = _Ink(image, unit)
        section = min(len(ends) - 1, np.searchsorted(ends, beats[i], side="right"))
        on = {s: bool(contact[s][i]) for s in "lr"}
        _title(ink, view, score, section, f, n, fps, left, right)
        _body(
            ink,
            camera,
            screen,
            i,
            on,
            centers,
            nearest,
            min(n - 1, trail * fps),
            labels,
        )
        _map(
            ink, np.array([left + 66, y + 83]), map_scale, pos, on, i, nearest, gap, leg
        )
        _timeline(
            ink,
            beats,
            contact,
            score,
            i,
            left + 298,
            right,
            y + 26,
            i / fps < score["times"][0],
        )
        yield image.reduce(factor) if factor > 1 else image
