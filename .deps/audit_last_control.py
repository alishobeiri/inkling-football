"""Attribute possession losses to the last carrier's own inputs and measure subsequent attacks."""
from collections import Counter
from pathlib import Path

from audit_attack_origins import origins
from branch_guard_receiver import ROOT
from circulation import pressure
from match_store import load_match,save
from test_circulation import OUT

LATEST=ROOT/"runs/staged-reliability/medium/20261202T231144780513Z"


def losses(g):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    for a in origins(g)[0]:
        t=a["tick"]-1
        while t>=0 and rows[t]["state"]["mode"]=="normal" and rows[t]["state"]["possession"][0]==-1:
            t-=1
        if t<0:
            continue
        s=rows[t]["state"]
        if s["mode"]!="normal" or s["possession"][0]!=0 or s["score"]!=rows[a["tick"]]["state"]["score"]:
            continue
        who=s["possession"][1]
        start=t
        while start and rows[start-1]["state"]["mode"]=="normal" and rows[start-1]["state"]["possession"]==[0,who]:
            start-=1
        actions=[r["reply"] for r in rows[start:t+1] if r["state"]["active"]==who]
        kicks=[k for k in actions if k in ("p","l","s","h")]
        z=rows[start]["state"]
        previous=start-1
        while previous>=0 and rows[previous]["state"]["mode"]=="normal" and rows[previous]["state"]["possession"][0]==-1:
            previous-=1
        prev=rows[previous]["state"] if previous>=0 else None
        prior="restart" if not prev or prev["mode"]!="normal" else "regain" if prev["possession"][0]==1 else (
            "same carrier" if prev["possession"][1]==who else "teammate")
        yield dict(seed=g["seed"],lost=a["tick"],last_control=t,first_control=start,shirt=who,
                   controlled=s["active"]==who,touches=t-start+1,previous=prior,
                   lead=s["score"][0]-s["score"][1],sprint="sprint" in s["sticky"],kicks=kicks,
                   gap=round(pressure(dict(s,active=who)),2),start_gap=round(pressure(dict(z,active=who)),2),
                   origin=a["origin"],goal=a["goals"],goal_tick=a["goal_tick"])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    result={}
    for stage,folder in (("candidate",LATEST),("incumbent",LATEST/"paired-switch-only")):
        records=[e for p in sorted(folder.glob("match-*.json")) for e in losses(load_match(p))]
        cohorts={}
        for name,events in (("all",records),("goals",[e for e in records if e["goal"]])):
            c=Counter()
            for e in events:
                c.update(cases=1,sprinting=e["sprint"],leading=e["lead"]>0,close=e["gap"]<=3,
                         short_control=e["touches"]<=5,last_carrier_kicked=bool(e["kicks"]),
                         short_contested=e["touches"]<=5 and e["start_gap"]<=3)
            cohorts[name]=c
        result[stage]=dict(counts=cohorts,goals=[e for e in records if e["goal"]])
    save(OUT/"latest-losses.json",result)
    print({m:r["counts"] for m,r in result.items()},flush=True)
