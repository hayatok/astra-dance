"""生成器は足の運び方に応じて、遊脚の横移動、高さ、靴の向きの強調時刻を分けます。"""

from bisect import bisect_left
from math import degrees, hypot, radians
from operator import itemgetter

from .accents import _seconds


def _unit(x):
    return max(0.0, min(1.0, x))


def shape(plan, event, mark, t, progress):
    """処理は離地から着地までの進み具合、高さの曲線に渡す時刻、靴の追加回転を返します。"""
    side, start, end, old, new, lift, extra = event
    fixed = progress, t, 0.0
    phrases = plan["phrases"]
    phrase = phrases[bisect_left(phrases, end, key=itemgetter("end"))]
    if phrase["footwork"] in {"kick", "tap", "pivot"}:
        return fixed
    # 処理は振り出す方向や脚の高さを大きく指定した動作と、脚を旋回させる動作を保ちます。
    if (lift > 0.27 or abs(extra[0]) > 0.05 or abs(extra[1]) > 0.21
            or max(abs(old[2]), abs(new[2])) > radians(35) or not 0 <= mark.get("pitch", 0) <= 20):
        return fixed

    times = plan["score"]["times"]
    duration = _seconds(times, end) - _seconds(times, start)
    sign = 1 if side == "l" else -1
    outward = sign * (new[0] - old[0])
    forward = old[1] - new[1]
    # 処理は時間が短い場合と、既に脚を速く運んでいる場合に、変化を小さくします。
    gain = _unit((duration - 0.22) / 0.11) * _unit((2.4 - hypot(outward, forward) / duration) / 0.95)
    if not gain:
        return fixed
    gain *= 0.58 + 0.27 * phrase["energy"] + 0.15 * phrase["sharpness"]
    close = _unit((-outward - 0.04) / 0.16)
    spread = _unit((outward - 0.04) / 0.20)
    advance = _unit((forward - 0.03) / 0.20)
    back = _unit((-forward - 0.03) / 0.20)
    high = _unit((lift - 0.12) / 0.09)

    # 横に寄せるとき、演者は先に膝の向きを戻し、足首を後から引き寄せます。
    # 脚を開くとき、演者は先に外へ運び、最後に膝を伸ばす時間を残します。
    delay = 0.13 * close - 0.046 * spread
    delay += (0.033 * advance - 0.041 * back) * (1.0 - max(close, spread))
    delay = min(0.145, gain * (delay + 0.017 * high))
    rise = gain * (0.011 * close + 0.012 * spread - 0.014 * back + 0.030 * high)
    turn = gain * (7.2 * spread - 16.8 * close - 3.6 * high)
    # 靴を内へ引く場合も、補間中の向きが正面を大きく通り越さないようにします。
    inward = max(0.0, 5.0 + sign * degrees(0.5 * (old[2] + new[2])))
    angle = radians(sign * max(turn, -inward))

    # 補正量とその一次、二次微分は水平移動の両端でゼロになります。
    x = t * (1.0 - t)
    bump = 64.0 * x**3
    return progress - delay * bump, t + rise * 16.0 * x**2, angle * bump * (1.0 + 0.88 * (0.5 - t))
