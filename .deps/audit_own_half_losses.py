"""Attribute own-half turnovers to the last carrier's touch and compare risky regains with retained ones."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path

from audit_contested_regains import regains
from audit_defensive_choices import scoring_attacks
from audit_last_control import losses
from branch_runner_or_carrier import LATEST
from match_store import load_match,save
from tactical_context import xy
from test_circulation import OUT as CIRCULATION

OUT=CIRCULATION/"own-half-loss-prevention"


def examine(g):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    scoring={r["tick"] for r in scoring_attacks(g)[0]}
    lost=[]
    for e in losses(g):
        i,k=e["last_control"],e["lost"]
        s=rows[i]["state"]
        if s["ball"][0]>=0:
            continue
        n=e["shirt"]
        kicks=[(t,rows[t]["reply"]) for t in range(max(e["first_control"],i-11),i+1)
               if rows[t]["state"]["active"]==n and rows[t]["reply"] in ("h","l","p","s")]
        kick=kicks[-1][1] if kicks else None
        loose=rows[i+1:k]
        travel=dist(xy(s["ball"]),xy(rows[k]["state"]["ball"]))*54.4
        if kick=="s":
            typ="after shot input"
        elif kick and loose and travel>=3:
            typ="pass input and ball travelled"
        elif kick:
            typ="pass input and immediate or short loss"
        elif travel<3:
            typ="short loss without kick"
        else:
            typ="loose ball without kick"
        lost.append(dict(seed=g["seed"],start=e["first_control"],last=i,tick=k,shirt=n,kick=kick,kind=typ,
            origin=e["previous"],ticks=e["touches"],gap=e["gap"],gap_at_start=e["start_gap"],distance=round(travel,1),
            score=e["lead"],goal=k in scoring,x=round(s["ball"][0]*54.4,1),turnover_x=round(rows[k]["state"]["ball"][0]*54.4,1)))
    recoveries=[r for r in regains(g) if r["x"]<0]
    return lost,recoveries


def report(folder):
    files=sorted(folder.glob("match-*.json"))
    lost,first=[],[]
    for p in files:
        l,r=examine(load_match(p))
        lost.extend(l)
        first.extend(r)
    def counts(rs):
        return dict(n=len(rs),mechanism=Counter(r["kind"] for r in rs),origin=Counter(r["origin"] for r in rs),
            last_input=Counter(r["kick"] or "none" for r in rs),regain_close_short=sum(
                r["origin"]=="regain" and r["gap_at_start"]<=3 and r["ticks"]<=5 for r in rs),
            short=sum(r["ticks"]<=5 for r in rs),close=sum(r["gap"]<=3 for r in rs))
    buckets={}
    for label,group in (("within3m",[r for r in first if r["nearest"]<=3]),("over3m",[r for r in first if r["nearest"]>3])):
        buckets[label]=dict(regains=len(group),lost_within_1s_before_teammate=sum(r["loss"] is not None and r["loss"]<=10 for r in group),
              lost_within_3s_before_teammate=sum(r["loss"] is not None for r in group))
    return dict(matches=len(files),losses=counts(lost),scoring_losses=counts([r for r in lost if r["goal"]]),
        regain_comparison=buckets,goals=[r for r in lost if r["goal"]],all_losses=lost)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(fresh20=LATEST,previous40=CIRCULATION/"confirmation/draw")
    with ThreadPoolExecutor(max_workers=2) as pool:
        js={k:pool.submit(report,folder) for k,folder in stages.items()}
        for k,j in js.items():
            v=j.result()
            save(OUT/(k+".json"),v)
            print(k,v["losses"],v["scoring_losses"],v["regain_comparison"],flush=True)
