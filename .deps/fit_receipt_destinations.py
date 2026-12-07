"""Check likely release targets against the native kick; the actual next owner is a different label."""
import json
import time
import numpy as np

from audit_first_hard_concessions import folders
from audit_reactive_outlet_contacts import DEST
from calibrate_native_pass_targets import fit
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from native_pass_target import dist as distribution
from receipt_destinations import route_features
from test_receipt_outlet_matches import STUDY

OUT=STUDY/"destinations"


def examples(group):
    rows=[]
    for folder in folders()[group]:
        for p in sorted(folder.glob("match-*.json")):
            g=load_match(p)
            for r in json.loads((DEST/group/p.name).read_text()):
                if r["mode"]!="pass" or r["kick"]!=4 or r["native_target"] is None:continue
                x,m=route_features(g["decisions"],r["tick"],r["usual"],r["nominal"])
                if not m[r["native_target"]]:continue
                rows.append((x,m,r["native_target"],r["nominal"]))
    return rows


def arrays(rows):return tuple(np.asarray(a) for a in zip(*rows))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Train a fixed-penalty conditional logit on observed short-pass releases "
        "in the earlier hard games. The features use the passer's current heading, movement button, velocity and receiver "
        "positions. Predict the simulator's selected target at physical kick contact. Test once on the forty newer games "
        "for top-one and top-two accuracy and whether ambiguity around the existing geometric guess is detectable. "
        "Exclude target IDs that were inactive at decision time and report coverage."))
    while not (DEST/"earlier.json").exists():time.sleep(2)
    x,m,y,nom=arrays(examples("earlier"));mu=x[m].mean(0);scale=np.maximum(.07,x[m].std(0))
    w=fit(np.clip((x-mu)/scale,-5,5),m,y,.03)
    save(OUT/"model.json",dict(weights=w.tolist(),mean=mu.tolist(),scale=scale.tolist()))
    while not (DEST/"recent.json").exists():time.sleep(2)
    a,b,c,n=arrays(examples("recent"));p=distribution(np.clip((a-mu)/scale,-5,5),b,w)
    top=np.argsort(-p,axis=1);idx=np.arange(len(c));conf=p[idx,top[:,0]]
    report=dict(train=len(y),test=len(c),nominal_correct=int((n==c).sum()),
                top1=int((top[:,0]==c).sum()),top2=int(((top[:,0]==c)|(top[:,1]==c)).sum()),
                high_confidence=int((conf>=.65).sum()),high_correct=int(((conf>=.65)&(top[:,0]==c)).sum()),
                changes=int((n!=top[:,0]).sum()),logloss=float(-np.log(p[idx,c]).mean()))
    save(OUT/"held.json",report);print(report,flush=True)
