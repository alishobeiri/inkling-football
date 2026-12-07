"""Can nearby historical pressing decisions tell which defender should engage on a new run?"""
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_pressure_before_shooting_range import OUT as PRESS,totals
from hard_evals import check,read,signature
from match_store import save
from short_pass_projection import projected
from shot_preparation import M,metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=PRESS/"matched-pressing-outcomes"
NEIGHBORS=16
OPTIONS=("usual","controlled","teammate")


def position(s,e):
    runner=metres(s["theirs"][e["carrier"]])
    future=projected(s,"theirs",e["carrier"],6)
    v=[(runner[0]+M)/10,abs(runner[1])/10,(future[0]-runner[0])/3,(M+metres(s["ours"][0])[0])/6]
    for name in ("active","other"):
        shirt=e[name]
        p=metres(s["ours"][shirt])
        later=projected(s,"ours",shirt,6)
        v.extend([max(-3,min(3,(p[0]-runner[0])/6)),min(4,abs(p[1]-runner[1])/6),
                  min(4,dist(later,future)/6)])
    return v


def collect(group):
    es=[]
    for f in read(TRACES/"design.json")["fixtures"][group]:
        p=Path(f)
        packet=read(PRESS/group/p.name)
        if packet["events"]:
            tr=load(trace_path(group,p))
            for e in packet["events"]:
                es.append(dict(e,seed=packet["seed"],x=position(tr["states"][e["tick"]],e)))
    return es


def closest(reference,x,seed):
    by_seed={}
    for e in reference:
        if e["seed"]==seed:
            continue
        d=dist(x,e["x"])
        if e["seed"] not in by_seed or d<by_seed[e["seed"]][0]:
            by_seed[e["seed"]]=(d,e)
    return [r for _,r in sorted(by_seed.values(),key=lambda v:(v[0],v[1]["seed"]))[:NEIGHBORS]]


def ranking(sample):
    counts={}
    for k in OPTIONS:
        a=[e["arms"][k] for e in sample]
        counts[k]=(sum(v["conceded"] for v in a),sum(v["shot"] for v in a),-sum(v["regain"] is not None for v in a))
    eligible=[k for k in OPTIONS if all(a<=b for a,b in zip(counts[k],counts["usual"]))]
    return min(eligible,key=lambda k:counts[k]),counts


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),neighbors=NEIGHBORS,source=signature(PRESS/"design.json"),
        method="Compare usual, personal pressure and teammate pressure on sixteen similar central runs from "
        "sixteen distinct public fixtures, excluding the evaluated match. Match visible carrier movement, "
        "keeper depth and both defenders' location and projected distance. Require no more goals conceded "
        "or shots and at least as many regains in the matched sample; break ties by goals against then shots "
        "then regains, preferring the usual input on exact ties. Evaluate with the original native branches. "
        "The separate archived outcomes are never reference examples. To move to a hosted prompt require "
        "lower shots, no loss of goals or secure regains, and three changed fixtures on both cohorts."))
    reference=collect("public")
    archive=collect("archived")
    check({e["seed"] for e in reference}.isdisjoint(e["seed"] for e in archive),"Shared pressure fixtures")
    for group,events in (("public",reference),("archived",archive)):
        picks=[]
        records=[]
        for e in events:
            sample=closest(reference,e["x"],e["seed"])
            check(len(sample)==NEIGHBORS,"Not enough independent reference matches")
            k,counts=ranking(sample)
            picks.append(k)
            records.append(dict(seed=e["seed"],tick=e["tick"],chosen=k,matched_counts=counts,
                                examples=[[v["seed"],v["tick"]] for v in sample]))
        arms=dict(usual=totals(events,["usual"]*len(events)),ranked=totals(events,picks))
        a,b=arms["usual"],arms["ranked"]
        changed=len({e["seed"] for e,k in zip(events,picks,strict=True) if k!="usual"})
        passed=(changed>=3 and b["conceded"]<=a["conceded"] and b["shots"]<a["shots"] and
                b["secure_regains"]>=a["secure_regains"] and b["scored"]>=a["scored"])
        save(OUT/(group+"-result.json"),dict(positions=len(events),changed_matches=changed,arms=arms,passed=passed,
                                             choices=records))
        print(group,changed,passed,b,flush=True)


if __name__=="__main__":
    main()
