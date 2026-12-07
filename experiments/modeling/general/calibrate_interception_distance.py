"""Fit the fraction of the passing line reached on an interception, then test on separate seeds."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

import numpy as np

from audit_pass_value_receivers import audit
from check_frozen_receiver_ranking import OUT as MATCH40, sources
from compare_clean_defenses import frozen_json
from map_value_after_receiving import games
from match_store import load_match, save
from player_pass_value import family
from score_expected_receiver_returns import OUT as ORIGINAL, TEST, read_case
from score_likely_interception import OUT as PARENT, cutout, score
from short_pass_projection import projected
from test_pass_value_by_receiver import HISTORY, MATCHED, NEW, OUT as TABLE, fixtures
from validate_opponent_turnover_value import turnovers


OUT = PARENT / "calibrated-distance"


def extract(job):
    group,p,source = job
    dest = OUT/"contacts"/p.name
    known = PARENT/"contacts"/p.name
    if not dest.is_file() and not known.is_file():
        save(dest,audit((group,p,source),capture_location=True))
    observed = json.loads((dest if dest.is_file() else known).read_text())["options"]
    earlier = json.loads((ORIGINAL/"contacts"/p.name).read_text())["options"]
    assert all(all(a[k] == v for k,v in b.items()) for a,b in zip(observed,earlier,strict=True))
    [case] = json.loads((source/group/p.name.replace("match-","seed-")).read_text())["records"]
    s = load_match(p)["decisions"][case["tick"]]["state"]
    rec = read_case(job)
    for a,c,o in zip(case["arms"],observed,rec["opts"],strict=True):
        near,start,end = cutout(s,a)
        defenders = [(n,family(s["theirs_roles"][n]),projected(s,"theirs",n,6)) for n,on in enumerate(s["theirs_active"]) if on]
        o.update(kick=a["kick"],origin_xy=start,target_xy=end,corridor_xy=(near["x"],near["y"]),defenders=defenders)
        if c["outcome"]=="opponent first":
            o.update(interception=c["control_metres"],actual_shirt=c["actual"])
    return rec


def fit(rows):
    lengths = defaultdict(list)
    for case in rows:
        for o in case["opts"]:
            if "interception" not in o:
                continue
            off = np.array(o["origin_xy"])
            line = np.array(o["target_xy"])-off
            fraction = np.clip(np.dot(np.array(o["interception"])-off,line)/max(.01,line@line),0,1)
            lengths[o["kick"]].append(fraction)
            lengths["all"].append(fraction)
    prior = np.mean(lengths["all"])
    return {k:float((sum(v)+12*prior)/(len(v)+12)) for k,v in lengths.items() if k!="all"}


def evaluate(cases, coefficients, train):
    errors = []
    for c in cases:
        for o in c["opts"]:
            start,end = np.array(o["origin_xy"]),np.array(o["target_xy"])
            point = start+coefficients[o["kick"]]*(end-start)
            n,f,_ = min(o["defenders"],key=lambda triple:dist(triple[2],point))
            o["cutout"] = dict(x=point[0],y=point[1],shirt=n,family=f)
            if "interception" in o:
                actual = o["interception"]
                o["location_errors"] = [dist(p,actual) for p in (start,end,point)]
                o["opponent_correct"] = n==o["actual_shirt"]
                errors.append([dist(p,actual) for p in (o["corridor_xy"],(start+end)/2,point)])
    result = score(cases,train)
    result["other_mean_errors_metres"] = dict(zip(("closest_marker_in_lane","midpoint","calibrated"),np.mean(errors,axis=0).tolist(),strict=True))
    return result


def main():
    jobs={mode:[(mode,p,TABLE if mode==NEW else MATCHED) for p in fixtures(mode)] for mode in (*HISTORY,*TEST)}
    forty = [(group,p,MATCH40) for group,ps in sources().items() for p in ps]
    fit_jobs = [e for k in HISTORY for e in jobs[k]]
    other = [e for k in TEST for e in jobs[k]]
    seen = {p.name for _,p,_ in fit_jobs+other+forty}
    assert len(seen)==len(fit_jobs)+len(other)+len(forty)==220
    train_paths = [p for p in games() if p.name not in seen]
    assert len(train_paths)==140
    (OUT/"contacts").mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(train=[p.name for _,p,_ in fit_jobs],test=[p.name for _,p,_ in other],
        sensitivity=[p.name for _,p,_ in forty],turnover_training=[p.name for p in train_paths],method=
        "Learn the fraction of the line from the ball to the projected target at the first opponent control. "
        "Use the mean observed fraction, clipped to the segment, by short/long/high pass with 12 pooled pseudo-observations. "
        "Fit only to verified interceptions from the original 100 training positions. On the separate 80 historical "
        "positions compare mean distance error with the origin, target, midpoint, and closest defender along the lane. "
        "Then report the same on the 40 positions motivating this refinement. Assess the downstream six-button scorer "
        "on both groups. Use 140 other seeds to estimate the values after opponent control to prevent replay leakage."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        fractions = fit(list(pool.map(extract,fit_jobs)))
        save(OUT/"fractions.json",fractions)
        train = [r for group in pool.map(turnovers,train_paths) for r in group]
        for name,items in (("held-out",other),("sensitivity",forty)):
            result = evaluate(list(pool.map(extract,items)),fractions,train)
            save(OUT/(name+".json"),result)
            print(name,result["mean_error_metres"],result["other_mean_errors_metres"],
                  {k:v["goals"] for k,v in result["results"].items()},flush=True)


if __name__=="__main__":
    main()
