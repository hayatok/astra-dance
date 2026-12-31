"""解析器は複数の音域で強弱の変化が同じ順序で戻る二つの区間を探します。"""

import numpy as np


def _band_features(samples, boundaries):
    """解析器は 16 kHz の音声を半拍ごとに周波数帯別に集計します。"""
    frame, hop = 1024, 320
    samples = samples / max(1e-12, float(np.abs(samples).max()))
    # 処理は約 47 Hz から 7 kHz までを対数間隔で分け、1 秒に 50 回、帯域ごとの強さを測ります。
    bands = np.rint(np.geomspace(3, 448, 25)).astype(int)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(samples, frame // 2), frame)[::hop]
    window = np.hanning(frame).astype(np.float32)
    data = np.empty((len(frames) + 1, len(bands) - 1), dtype=float)
    data[0] = 0
    for i in range(0, len(frames), 256):
        spectrum = np.abs(np.fft.rfft(frames[i : i + 256] * window)) ** 2
        data[1 + i : 1 + i + len(spectrum)] = np.add.reduceat(spectrum, bands, axis=1)[:, :-1]
    # 処理は強い立ち上がりを窓内に収めるため、集計の先頭だけを 1/8 拍前にずらします。
    shift = np.diff(boundaries) / 8
    boundaries = boundaries - np.r_[shift[0], shift]
    edges = np.empty(2 * len(boundaries) - 1)
    edges[::2] = boundaries
    edges[1::2] = (boundaries[:-1] + boundaries[1:]) / 2
    indices = np.rint(edges * 50).clip(0, len(frames)).astype(int)
    np.cumsum(data, axis=0, out=data)
    power = np.diff(data[indices], axis=0) / np.maximum(1, np.diff(indices)[:, None])
    return np.log1p(np.sqrt(np.maximum(power, 0))).reshape(len(boundaries) - 1, 2, -1)


def _best(features, meter):
    n, parts, bands = features.shape
    start = np.vstack((np.zeros(bands), np.cumsum(features.sum(axis=1), axis=0)))
    # 処理は離れた二つの拍を一度だけ比べ、その積をずらして合計します。
    flat = features.reshape(n, -1)
    prod = np.einsum("ij,kj->ik", flat, flat)
    total = np.zeros_like(prod)
    top = None
    for length in range(1, min(n // 2, 8 * meter) + 1):
        size = n - length + 1
        total[:size, :size] += prod[length - 1 :, length - 1 :]
        if length not in (meter * 4, meter * 8):
            continue
        # 処理は各区間の帯域ごとの平均を引き、普段から大きい音だけに順位が左右されるのを防ぎます。
        mean = (start[length:] - start[:-length]) / np.sqrt(parts * length)
        corr = total[:size, :size] - np.einsum("ij,kj->ik", mean, mean)
        norm = np.sqrt(np.maximum(corr.diagonal(), 1e-8))
        corr /= norm[:, None]
        corr /= norm[None, :]
        # 比較する二つの区間は互いに重ならないものに限ります。
        corr = np.triu(corr, k=length)
        a, b = np.unravel_index(corr.argmax(), corr.shape)
        value = float(corr[a, b])
        rank = value * (length / meter) ** 0.25
        if value > 0 and (top is None or rank > top[0]):
            top = rank, value, int(a), int(b), length
    return top


def _support(features, a, b, length, meter):
    count = length // meter
    x = np.array([features[k : k + length] for k in (a, b)]).reshape(2, count, -1, features.shape[-1])
    x = (x - x.mean(axis=2, keepdims=True)).reshape(2, count, -1)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    sim = x[0] @ x[1].T
    values = sim.diagonal().copy()
    np.fill_diagonal(sim, -np.inf)
    # 処理は同じ位置の小節同士が左右どちらから見ても他のどの位置より似ているかを調べます。
    alternate = np.maximum(sim.max(axis=0), sim.max(axis=1))
    return values, int(np.sum(values > alternate + 1e-5))


def phrase_returns(samples, boundaries, meter):
    """解析器は 4 小節と 8 小節を比較し、聴き直す候補を最大 1 組返します。"""
    n = len(boundaries) - 1
    # 比較表は拍数の二乗に比例するため、処理は長大な入力や半拍内の標本が少ない入力を省きます。
    if n < 8 * meter or n > 1024 or len(samples) < 4 * n * 320:
        return []
    features = _band_features(samples, np.asarray(boundaries))
    top = _best(features, meter)
    if top is None:
        return []
    _, score, a, b, length = top
    values, matched = _support(features, a, b, length, meter)
    if np.median(values) < 0.50 or matched < 4 or 2 * matched <= len(values):
        return []
    return [
        {
            "starts": [a, b],
            "seconds": [round(float(boundaries[k]), 6) for k in (a, b)],
            "beats": length,
            "correlation": round(float(np.clip(score, -1, 1)), 4),
            "bar_correlations": np.clip(values, -1, 1).round(4).tolist(),
            "matched_bars": matched,
        }
    ]
