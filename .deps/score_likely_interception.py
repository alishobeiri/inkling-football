"""Test whether pricing a possible interception at its expected location improves pass choices."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

import numpy as np

from audit_pass_value_receivers import audit
from check_frozen_receiver_ranking import OUT as PAIRED, sources
from compare_clean_defenses import frozen_json
from estimate_paired_pass_returns import effect
from map_value_after_receiving import games
from match_store import load_match, save
from player_pass_value import family
from score_expected_receiver_returns import OUT as BASE, averaged, probabilities
from short_pass_projection import projected
from shot_preparation import metres
from validate_opponent_turnover_value import OUT as PARENT, turnovers
from validate_player_location_values import predict


OUT = PARENT / "matched-passes"
MODES = ("nearest_short", "old_score", "intercept_place", "intercept_place_and_player")


def cutout(s, target):
    start = metres(s["ball"])
    end = projected(s,"ours",target["shirt"],6)
    length = dist(start,end)
    candidates = []
    fractions = (.65,.8,.95,1.) if target["kick"] == "h" else (.15,.3,.45,.6,.75,.9,1.)
    for fraction in fractions:
        point = tuple(a+fraction*(b-a) for a,b in zip(start,end))
        lead = min(8, 4+fraction*length/2)
        for n,on in enumerate(s["theirs_active"]):
            if on:
                gap = dist(point,projected(s,"theirs",n,lead))
                candidates.append((gap+.5*fraction, n, point))
    _,n,point = min(candidates)
    return dict(x=point[0],y=point[1],shirt=n,family=family(s["theirs_roles"][n])),start,end


def read(job):
    group,path = job
    saved = OUT / "contacts" / path.name
    if not saved.exists():
        save(saved, audit((group,path,PAIRED), capture_location=True))
    contacts = json.loads(saved.read_text())["options"]
    historic = json.loads((BASE/"contacts"/path.name).read_text())["options"]
    for actual,prior in zip(contacts,historic,strict=True):
        assert all(actual[k] == v for k,v in prior.items())
    verified = json.loads((PAIRED/"verified"/path.name).read_text())
    [case] = json.loads((PAIRED/group/path.name.replace("match-","seed-")).read_text())["records"]
    s = load_match(path)["decisions"][case["tick"]]["state"]
    for opt,arm,c in zip(verified["opts"],case["arms"],contacts,strict=True):
        point,start,end = cutout(s,arm)
        opt["cutout"] = point
        if c["outcome"] == "opponent first":
            seen = c["control_metres"]
            opt["location_errors"] = [dist(p,seen) for p in (start,end,(point["x"],point["y"]))]
            opt["opponent_correct"] = point["shirt"] == c["actual"]
    return verified


def main():
    paths = games()
    jobs = [(group,p) for group,ps in sources().items() for p in ps]
    assert len(jobs)==40 and not {p.stem for p in paths}.intersection(p.stem for _,p in jobs)
    (OUT/"contacts").mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(training=[p.stem for p in paths],evaluation=[p.stem for _,p in jobs],method=
        "Retrospective sensitivity test on 40 matched pass decisions from two medium policies, six native kicks "
        "per decision. Freeze the existing named-receiver, interception and other outcome probabilities. Keep "
        "the old named and residual returns. Change only the direct interception return, pricing the opponent "
        "gaining control at the most closely defended point along the predicted passing line. On high passes "
        "only consider its final 35 percent. Compare position alone and position with defender role and shirt. "
        "Use the same 30-second opponent-control estimates learned on 220 disjoint match seeds. The forecast "
        "uses only the pre-kick observation. Audit the actual interception position in native replays and score "
        "forecast error relative to the ball origin and named receiver. Report actual subsequent 30-second "
        "goals versus reference and previous scorer, along with match-bootstrap intervals. Those 40 outcomes "
        "have been used for other score comparisons. A gain still needs a fresh prospective comparison."))
    with ProcessPoolExecutor(max_workers=2) as pool:
        train = [r for group in pool.map(turnovers,paths) for r in group]
        cases = list(pool.map(read,jobs))
    report = score(cases,train)
    save(OUT/"result.json",report)
    print({k:v["goals"] for k,v in report["results"].items()},report["mean_error_metres"],flush=True)


def score(cases,train):
    model = json.loads((BASE/"model.json").read_text())
    targets = [o["cutout"] for c in cases for o in c["opts"]]
    values = iter(predict(train,targets))
    goals = {k:[] for k in MODES}
    chosen = {k:[] for k in MODES}
    errors = []
    identities = []
    for c in cases:
        opts = c["opts"]
        prob = probabilities(opts,model["completion"],model["interception_after_failed_target"])
        ranks = {k:[] for k in MODES}
        for o,p in zip(opts,prob,strict=True):
            forecast = next(values)
            if "location_errors" in o:
                errors.append(o["location_errors"])
                identities.append(o["opponent_correct"])
            a = averaged(model["receipt_cells"],o["cells"])
            b,d = [averaged(model["other_returns"],[k,k+"/"+o["origin"]]) for k in ("intercept","other")]
            base = p[0]*a+p[2]*d
            for mode,v in zip(MODES,(0.,base+p[1]*b,base+p[1]*(forecast[1,0]-forecast[1,1]),
                                     base+p[1]*(forecast[3,0]-forecast[3,1])),strict=True):
                ranks[mode].append(v)
        for mode,v in ranks.items():
            j = int(np.argmax(v))
            chosen[mode].append(j)
            goals[mode].append(opts[j]["thirty"])
    results = {}
    for mode,rs in goals.items():
        g = np.array(rs)
        result = dict(goals=g.sum(axis=0).tolist())
        for ref in MODES[:2]:
            d = g-np.array(goals[ref])
            result[ref] = dict(changed=sum(i!=j for i,j in zip(chosen[mode],chosen[ref])),effect=effect(d[:,0]-d[:,1]))
        results[mode] = result
    report = dict(positions=len(cases),attempts=len(targets),direct_interceptions=len(errors),correct_opponent=sum(identities),
        mean_error_metres=dict(zip(("origin","named_destination","forecast_interception"),np.mean(errors,axis=0).tolist(),strict=True)),
        results=results)
    return report


if __name__=="__main__":
    main()
