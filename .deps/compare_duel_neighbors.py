"""Check whether physically similar held-out duels predict a better direction than arbitrary steering."""
from collections import Counter
from hashlib import sha256
import json
import sys

import numpy as np

from audit_running_balls import fixtures as archives
from branch_box_approach import CACHE,PARENT,ROOT,cohort,groups
from carrier_turn import MIRROR,comparable,neighbor_scores
from evaluate_inkling import DecisionCache
from learn_carrier_turn import OUT as TURNS,stats
from match_store import save
from tactical_context import KEYS

OUT = TURNS/"similar-duels"


def table(rows):
    xx, vv, rr = [],[],[]
    for r in rows:
        x, sign = comparable(r["motion"])
        xx.append(x)
        base = r["outcomes"]["usual"]
        values, regains = [],[]
        for k in KEYS:
            v = r["outcomes"][k if sign==1 else MIRROR[k]]
            values.append(1.5*(base["ga"]-v["ga"])+v["gf"]-base["gf"])
            regains.append(int((v["regain"] or 101)<=30)-int((base["regain"] or 101)<=30))
        vv.append(values)
        rr.append(regains)
    return dict(positions=np.array(xx),value=np.array(vv),regain=np.array(rr))


def assess(rows,pred,margin):
    r = stats(rows,pred,margin)
    for c,sc in zip(rows,pred,strict=True):
        key = KEYS[int(sc.argmax())] if sc.max()>=margin else "usual"
        random = [v for k,v in c["outcomes"].items() if k not in ("usual",c["observed"])] if key not in ("usual",c["observed"]) else [c["outcomes"]["usual"]]
        for metric in ("ga","gf"):
            r["uniform_"+metric] += sum(v[metric] for v in random)/len(random)
    return r


def qualifies(r,n,saved):
    return (r["intervened"]>=n and r["base_ga"]-r["ga"]>=saved and r["gf"]>=r["base_gf"] and
            r["attack"]<=r["base_attack"] and r["ga"]<r["uniform_ga"])


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(method="Mirror all eight paired physical trials by the position of the carrier "
         "relative to the outfielder. Predict goal differences from 16, 32 or 64 similar training duels with "
         "or without a small three-second recovery bonus. Five-fold match-disjoint predictions must save "
         "two goals over the parent and beat the exact average of arbitrary changed headings at the same openings, "
         "on at least 30 changes without reducing goals for. Reserve sixty whole fixtures for one final test."))
    if "--design-only" in sys.argv:
        return
    train_paths = archives()
    paths = [TURNS/"train"/p.name.replace("match-","seed-") for p in train_paths]
    if not all(p.is_file() for p in paths):
        raise RuntimeError("Directional training replays are incomplete")
    rows = [r for p in paths for r in json.loads(p.read_text())["records"]]
    groups_by_seed = {s:i%5 for i,s in enumerate(sorted({r["seed"] for r in rows}))}
    reports = {}
    for i in range(5):
        trained = table([r for r in rows if groups_by_seed[r["seed"]] != i])
        held = [r for r in rows if groups_by_seed[r["seed"]] == i]
        for k in (16,32,64):
            for bonus in (0.,.15):
                p = [neighbor_scores(r["motion"],trained,k,bonus) for r in held]
                for margin in (.03,.10):
                    reports.setdefault((k,bonus,margin),Counter()).update(assess(held,p,margin))
    candidates = [dict(neighbors=k,bonus=b,margin=m,metrics=r) for (k,b,m),r in reports.items()]
    save(OUT/"training.json",candidates)
    viable = [c for c in candidates if qualifies(c["metrics"],30,2)]
    if not viable:
        save(OUT/"decision.json",dict(stopped="training folds"))
        print("Stopped on training folds",len(rows),flush=True)
        return
    model = max(viable,key=lambda c:(c["metrics"]["base_ga"]-c["metrics"]["ga"],c["metrics"]["gf"],c["neighbors"]))
    trained = table(rows)
    file = OUT/"duels.npz"
    np.savez_compressed(file,**trained)
    cfg = {k:model[k] for k in ("neighbors","bonus","margin")}
    save(OUT/"model.json",dict(cfg,path=str(file.relative_to(ROOT)),sha256=sha256(file.read_bytes()).hexdigest()))
    print("selected",model,flush=True)
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        reserved = cohort(groups()["test"],"test",cache,turns=True)
    finally:
        cache.db.close()
    pred = [neighbor_scores(r["motion"],trained,cfg["neighbors"],cfg["bonus"]) for r in reserved]
    r = assess(reserved,pred,cfg["margin"])
    save(OUT/"decision.json",dict(result=r,advance=qualifies(r,15,1)))
    print("reserved",r,flush=True)


if __name__ == "__main__":
    main()
