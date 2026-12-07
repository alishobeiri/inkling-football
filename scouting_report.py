"""Attach coarse short-horizon outcome estimates from training-position replays to the live action choices."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from scout_context import action_features, candidate_keys, fixed_features
from defensive_context import report as defense_report
from set_piece_context import report as set_piece_report

ROOT=Path(__file__).resolve().parent


@lru_cache(maxsize=3)
def model_at(relative, expected):
    path=ROOT/relative
    if sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("The scout predictor differs from its frozen training artifact.")
    return cv2.ml.RTrees_load(str(path))


def report(state, previous, features):
    cfg=features["scout"]
    base=defense_report(state,previous,features) if "defending" in features else set_piece_report(state,features)
    if state["mode"]!="normal":
        return base
    possession=state["possession"][0]
    phase="attack" if possession==0 else "defense" if possession==1 else "loose"
    if phase not in cfg["phases"]:
        return base
    keys=candidate_keys(base)
    if len(keys)<2:
        return base
    fixed=fixed_features(state)
    X=np.asarray([action_features(fixed,k) for k in keys],dtype=np.float32)
    values=model_at(cfg["file"],cfg["sha256"]).predict(X)[1].ravel()
    spread=float(np.ptp(values))
    if spread<cfg["minimum_spread"]:
        return base
    lo=float(values.min())
    ranks=[("favorable" if (v-lo)/spread>.75 else "unfavorable" if (v-lo)/spread<.25 else "mixed") for v in values]
    return base+"\nEstimated near-term possession and field position for these keys: "+", ".join(f"{k} {rank}" for k,rank in zip(keys,ranks))+"."
