"""Test existing next-receiver probabilities on the exact development openings of the new defender."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import dist
from pathlib import Path

from check_passing_threat_before_marking_a_runner import HEAD, HORIZON, label
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature, verified_game
from mark_the_pass_while_a_teammate_closes import offer
from match_store import save
from measure_the_pass_behind_the_presser import OUT as BASE
from opponent_receiver import NO_PASS, encode, probabilities, weights
from replay_box_entry_choices import fixtures
from shot_preparation import metres


OUT=BASE/"forecast-at-the-same-opening"


@lru_cache(maxsize=1)
def model():
    cfg=read(HEAD)
    return weights(cfg["path"],cfg["sha256"])


def rank(s,key,initial):
    geometry={k:initial[k] for k in ("active","carrier","helper")}
    reachable={}
    for j,on in enumerate(s["theirs_active"]):
        if on and j not in (0,initial["carrier"]):
            cue=offer(s,key,dict(geometry,receiver=j))
            if cue:
                reachable[j]=cue
    check(initial["receiver"] in reachable,"Initial lane missing from ranking")
    x,mask=encode(s)
    odds=probabilities(x,mask,model())
    receiver=max(reachable,key=lambda j:odds[j])
    return reachable[receiver],float(odds[receiver]),float(odds[NO_PASS]),odds


def inspect(job):
    p,source=job
    g=verified_game(p.parent,int(p.stem[6:]))
    check(source["source"]==signature(p),"Opening fixture changed")
    rows=g["decisions"]
    events=[]
    for e in source["openings"]:
        t=e["tick"]
        if t+HORIZON>=len(rows):
            continue
        r=rows[t]
        s=r["state"]
        cue=offer(s,r["reply"])
        check(cue and cue["receiver"]==e["named"],"Different geometric opening")
        best,prob,p_none,odds=rank(s,r["reply"],cue)
        available=[j for j,on in enumerate(s["theirs_active"]) if on and j!=cue["carrier"]]
        nearest=min(available,key=lambda j:dist(metres(s["ball"]),metres(s["theirs"][j])))
        top=max(available,key=lambda j:odds[j])
        seen=label(rows,t)
        events.append(dict(seed=g["seed"],tick=t,geometric=cue["receiver"],ranked=best["receiver"],nearest=nearest,
            any_receiver=top,p_ranked=prob,p_geometric=float(odds[cue["receiver"]]),p_any=float(odds[top]),
            p_none=p_none,factual=int(seen)))
    return events


def summarize(events):
    positives=[e for e in events if e["factual"]!=NO_PASS]
    high=[e for e in events if e["p_ranked"]>=.25]
    stats=Counter()
    for e in events:
        stats.update({k:int(e[k]==e["factual"]) for k in ("geometric","nearest","ranked","any_receiver")})
    return dict(positions=len(events),completed=len(positives),correct=stats,changed_receiver=sum(e["ranked"]!=e["geometric"] for e in events),
                high=len(high),high_correct=sum(e["ranked"]==e["factual"] for e in high),
                high_geometric=sum(e["geometric"]==e["factual"] for e in high),expected_high=sum(e["p_ranked"] for e in high),
                expected_no_transfer=sum(e["p_none"] for e in events),actual_no_transfer=len(events)-len(positives))


def main():
    OUT.mkdir(exist_ok=True)
    old=read(HEAD.parent/"design.json")
    groups=fixtures()
    used=set(old["training"]+old["tuning"]+old["test"])
    check(not used.intersection(int(p.stem[6:]) for g in ("public","archived") for p in groups[g]),"Forecast training overlaps trials")
    frozen_json(OUT/"design.json",dict(model=read(HEAD),source=signature(BASE/"design.json"),code=signature(Path(__file__)),
        method="At the exact same team-pressure openings, compare the nearest-goal reachable runner to "
        "the reachable runner with the highest previously trained probability of the next opposing receipt. "
        "Compare also the nearest and most likely of all other opponents, including players outside @'s reach. "
        "A label is the first different opponent in control within 2.8 seconds before a goal, stoppage or our "
        "control. Score abstentions at a fixed 25% probability. To enter game tests, require at least five "
        "high-probability opportunities per group, at least 25% correct there, forecast bias within 15 points, "
        "and no fewer correct identifications than the geometric choice on either group."))
    for group in ("public","archived"):
        source={g["seed"]:g for g in read(BASE/(group+"-games.json"))}
        with ProcessPoolExecutor(2) as pool:
            events=[e for game in pool.map(inspect,[(p,source[int(p.stem[6:])]) for p in groups[group]]) for e in game]
        result=summarize(events)
        n=result["high"]
        result["passed"]=(n>=5 and result["high_correct"]>=.25*n and result["high_correct"]>=result["high_geometric"]
                          and abs(result["high_correct"]-result["expected_high"])<=.15*n
                          and result["correct"]["ranked"]>=result["correct"]["geometric"])
        save(OUT/(group+"-result.json"),dict(**result,events=events))
        print(group,result,flush=True)


if __name__=="__main__":
    main()
