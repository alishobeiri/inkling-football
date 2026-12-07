"""Estimate whether an attempted pass ends in a referee offside, a completion or a turnover."""
import numpy as np

from moving_offside import projection
from onside_passing import margin
from pass_destination import features


def encode(rows, i, key):
    players, active, _ = features(rows, i, key)
    s = rows[i]["state"]
    geometry = np.zeros((len(players), 4), dtype=np.float32)
    for n, available in enumerate(active[:-1]):
        if available:
            geometry[n] = [margin(s, n), *(projection(s, n, t) for t in (3, 7, 12))]
    return np.concatenate((players, geometry), axis=1), active


def probabilities(players, mask, weights):
    z = np.clip((players - weights["mean"]) / weights["scale"], -8, 8)
    for j in range(3):
        z = z @ weights[f"w{j}"] + weights[f"b{j}"]
        if j < 2:
            z = np.maximum(z, 0)
    scores = np.concatenate((z[..., 0], z[..., :-1, 1]), axis=-1)
    valid = np.concatenate((mask, mask[..., :-1]), axis=-1)
    scores = np.where(valid, scores, -1e5)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return p[..., 12:].sum(axis=-1), p[..., :11].sum(axis=-1)
