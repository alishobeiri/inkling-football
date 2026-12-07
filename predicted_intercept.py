"""Add an interception bearing estimated from earlier, disjoint football matches."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from set_piece_context import report as standard_report
from defensive_context import report as defensive_report
from tactical_context import KEYS
from pitch_prediction import features as pitch_features

ROOT=Path(__file__).resolve().parent


@lru_cache(maxsize=3)
def predictor(file,digest):
    path=ROOT/file
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Unexpected interception forecast artifact")
    return cv2.ml.RTrees_load(str(path))


def report(state,previous,config):
    cfg=config["interception_forecast"]
    base=defensive_report(state,previous,config) if "defending" in config else standard_report(state,config)
    team=state["possession"][0]
    phase="loose" if team==-1 else "opponent" if team==1 else "ours"
    if (phase not in cfg["phases"] or state["mode"]!="normal" or state["active"]==0 or
        state["ball"][0]>cfg.get("apply_before_x",1.1) or ". " not in base):
        return base
    X=np.asarray([pitch_features(state)],np.float32)
    votes=predictor(cfg["file"],cfg["sha256"]).getVotes(X,0)
    counts=votes[1]
    i=int(counts.argmax())
    if counts[i]/counts.sum()<cfg["confidence"]:return base
    key=KEYS[int(votes[0,i])]
    desc,body=base.split(". ",1)
    if "\n" in body:return base
    grouped={}
    for item in body.split(" | "):
        if "=" not in item:return base
        k,labels=item.split("=",1)
        for label in labels.split(" and "):
            chosen=key if label in ("challenge carrier","intercept its path") else k
            grouped.setdefault(chosen,[]).append(label)
    return desc+". "+" | ".join(f"{k}={' and '.join(v)}" for k,v in grouped.items())
