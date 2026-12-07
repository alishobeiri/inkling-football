"""Grade moves toward a forecast expert defender position on independent native box-entry branches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from delivery_approach import displacement
from hard_evals import check,read,signature
from learn_where_a_strong_defender_runs import OUT as MODEL,STEPS,forecast,geometry
from match_store import load_match,save
from passing_targets import held_key
from replay_box_entry_choices import PARENT,fixtures
from replay_defensive_footwork_at_box_entry import OUT as BANK
from short_pass_projection import UNIT
from shot_preparation import metres


OUT=MODEL/"footwork-outcomes"


def choices(s,usual,model,motion):
    facts=geometry(s)
    current=displacement(s,usual,STEPS,motion)
    if not facts or current is None:
        return
    features,sign=facts
    vx,vy=metres(s["ours_direction"][s["active"]])
    x,y=forecast(features,np.array([STEPS*vx,sign*STEPS*vy]),model)[0]
    target=(x,sign*y)
    candidates=[(dist(displacement(s,k,STEPS,motion),target),k) for k in UNIT]
    distance,key=min(candidates)
    gap=dist(current,target)
    if key==usual or gap-distance<1.e-6:
        return
    return dict(key=key,expected_improvement=gap-distance,goalward=target[0],across=target[1],
                usual_distance=gap,alternative_distance=distance)


def grade_events(bundle):
    group,path=bundle
    packet=read(BANK/group/path.name)
    check(packet["source"]==signature(path),"Different football episode")
    if not packet["events"]:
        return []
    g=load_match(path)
    model_path=MODEL/"six-tick-run.npz"
    cfg=read(PARENT/"players/current/features.json")
    motion=cfg["defend_wide_delivery"]["approach_model"]
    result=[]
    with np.load(model_path) as raw:
        model={k:raw[k] for k in raw.files}
    for e in packet["events"]:
        s=g["decisions"][e["tick"]]["state"]
        pick=choices(s,e["usual"],model,motion)
        original=e["arms"][e["usual"]]
        alternative=e["arms"][pick["key"]] if pick is not None else original
        result.append(dict(seed=g["seed"],tick=e["tick"],usual=e["usual"],proposed=pick,original=original,
                           alternative=alternative))
    return result


def score(records,threshold):
    c=Counter()
    for r in records:
        selected=r["proposed"] is not None and r["proposed"]["expected_improvement"]>=threshold
        a=r["alternative"] if selected else r["original"]
        c.update(cases=1,changed=selected,ga=a["conceded"],gf=a["scored"],regains=a["regain"] is not None,
                 penalties=a["penalty"])
    return c


def main():
    check(read(MODEL/"forecast.json")["advance"],"Unvalidated positioning forecast")
    groups=fixtures()
    expert={n for ids in read(MODEL/"design.json")["seeds"].values() for n in ids}
    check(all(int(p.stem[6:]) not in expert for paths in groups.values() for p in paths),"Reference fixture overlap")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(MODEL/"six-tick-run.npz"),
        method="At an opponent box entry, estimate the position a reference outfielder would reach in 0.6 s. "
        "Compare feasible held directions using the calibrated movement equations. Fit a minimum distance "
        "improvement on the twenty tuning matches only, requiring at least five changed moves. Grade one "
        "changed input followed by common subsequent inputs in five-second native branches. Require no "
        "additional goals or penalties against, preserved attack and regains in both independent groups, "
        "and fewer total goals conceded before testing this reference position in a hosted prompt."))
    threshold=None
    passed=True
    saved=0
    with ProcessPoolExecutor(2) as pool:
        for group in ("tune","public","archived"):
            rows=[r for part in pool.map(grade_events,[(group,p) for p in groups[group]]) for r in part]
            baseline=score(rows,float("inf"))
            if group=="tune":
                grid=[(d,score(rows,d)) for d in (0.,.1,.25,.5,.75,1.,1.5)]
                options=[(d,c) for d,c in grid if c["changed"]>=5]
                if not options:
                    save(OUT/"decision.json",dict(advance=False,stopped_at="no actions on tune"))
                    return
                threshold=min(options,key=lambda v:(v[1]["ga"],v[1]["penalties"],-v[1]["regains"],-v[0]))[0]
                frozen_json(OUT/"threshold.json",dict(min_metres=threshold))
            candidate=score(rows,threshold)
            save(OUT/(group+".json"),dict(usual=baseline,position=candidate,cases=rows))
            if group!="tune":
                passed &= (candidate["changed"]>=3 and candidate["ga"]<=baseline["ga"] and candidate["gf"]>=baseline["gf"]
                           and candidate["regains"]>=baseline["regains"] and candidate["penalties"]<=baseline["penalties"])
                saved+=baseline["ga"]-candidate["ga"]
            print(group,threshold,baseline,candidate,flush=True)
    save(OUT/"decision.json",dict(advance=passed and saved>0,concessions_prevented=saved))


if __name__=="__main__":
    main()
