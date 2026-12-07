"""Estimate the next opposing receiver from the current carrier, runners and passing lanes."""
from functools import lru_cache
from hashlib import sha256
from math import hypot
from pathlib import Path
import numpy as np

from tactical_context import lane_gap, xy

ROOT = Path(__file__).resolve().parent
NO_PASS = 11
METRES = 54.4


def encode(s):
    side, carrier = s["possession"]
    assert side == 1
    bx, by = xy(s["ball"])
    sign = 1 if by >= 0 else -1
    vx, vy = xy(s["ball_direction"])
    cx, cy = xy(s["theirs"][carrier])
    u, v = xy(s["theirs_direction"][carrier])
    defenders = [xy(p) for p, on in zip(s["ours"], s["ours_active"]) if on]
    line = min(0, bx, sorted(x for x, _ in defenders)[1])
    active = xy(s["ours"][s["active"]])
    def nearest(x, y):
        return min(hypot(x - dx, y - dy) for dx, dy in defenders)
    context = [bx, by*sign, (bx-cx), (by-cy)*sign, vx, vy*sign, u, v*sign, nearest(cx, cy), bx-line]
    rows = []
    available = []
    for i in range(NO_PASS + 1):
        missing = i == NO_PASS
        x, y = (cx, cy) if missing else xy(s["theirs"][i])
        dx, dy = (0., 0.) if missing else xy(s["theirs_direction"][i])
        length = max(.001, hypot(x-cx, y-cy))
        forward_alignment = ((x-cx)*u+(y-cy)*v) / (length*max(.001, hypot(u, v)))
        geometry = [x, y*sign, x-cx, (y-cy)*sign, dx, dy*sign, length, nearest(x, y),
                    min(.5, lane_gap((cx, cy), (x, y), defenders)), x-line,
                    active[0]-x, (active[1]-y)*sign]
        rows.append([e*METRES for e in (*context, *geometry)] +
                    [forward_alignment, float(i==0), float(missing), s["ball"][2]])
        available.append(missing or (i != carrier and s["theirs_active"][i]))
    return np.asarray(rows, dtype=np.float32), np.asarray(available)


@lru_cache(maxsize=2)
def weights(path, signature):
    source = ROOT / path
    if sha256(source.read_bytes()).hexdigest() != signature:
        raise ValueError("Changed opponent receiver weights")
    with np.load(source, allow_pickle=False) as data:
        return dict(data)


def probabilities(x, available, params):
    z = np.clip((x-params["mean"])/params["scale"], -8, 8)
    for i in range(2):
        z = np.maximum(0, z @ params[f"w{i}"] + params[f"b{i}"])
    logits = (z @ params["w2"] + params["b2"])[..., 0]
    logits = np.where(available, logits, -1e5)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return p/p.sum(axis=-1, keepdims=True)
