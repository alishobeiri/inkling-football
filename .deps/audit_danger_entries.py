"""Count distinct attacks reaching danger and measure the first defensive response."""
import json
from collections import Counter
from math import dist
from pathlib import Path
from statistics import median

from test_danger_press import OUT, SCREEN, SEEDS, audit
from closest_presser import METRES, geometry
from danger_press import danger
from match_store import load_match,save
from tactical_context import xy


def entries(g):
    rows=g["decisions"];last=None;attack=None;report=[]
    for i,row in enumerate(rows):
        s=row["state"];side=s["possession"][0]
        if attack is not None:
            ended=s["mode"]!="normal" or s["score"]!=attack["score"] or side==0 or i-last>14
            if ended:
                attack["conceded"]=s["score"][1]>attack["score"][1]
                attack["regained"]=side==0
                report.append(attack);attack=None
        if side!=1 or s["mode"]!="normal":continue
        last=i
        if attack is None:
            attack=dict(score=s["score"],start=i,entry=None,response=None)
        f=geometry(s)
        if f is None:continue
        zone=danger(s,f["carrier"])
        if not zone:continue
        if attack["entry"] is None:attack["entry"]=i
        if attack["response"] is None and i+1<len(rows):
            n=f["closest"];p=xy(s["ours"][n]);nxt=rows[i+1]["state"]
            # Use a fixed carrier location, so a carrier running into a stationary
            # defender does not count as the defender stepping up to press.
            gain=(dist(p,f["carrier"])-dist(xy(nxt["ours"][n]),f["carrier"]))*METRES
            if f["gap"][n]<=2 or (f["gap"][n]<7 and gain>.15):
                attack["response"]=i-attack["entry"]
    if attack is not None:
        report.append(dict(attack,conceded=g["score"][1]>attack["score"][1],regained=False))
    return report


def summarize(folder):
    events=[];counts=Counter()
    for seed in SEEDS:
        g=load_match(folder/f"match-{seed}.json");events.extend(entries(g));counts.update(audit(g))
    entered=[e for e in events if e["entry"] is not None];delays=[r["response"] for r in entered if r["response"] is not None]
    return dict(attacks=len(events),entered=len(entered),entries_that_conceded=sum(r["conceded"] for r in entered),
                responded=len(delays),response_within_05s=sum(v<=5 for v in delays),
                median_response_s=median(delays)/10 if delays else None,defense=counts)


if __name__=="__main__":
    for mode in ("usual","danger-only","contain","band","screen"):
        dst=OUT/f"entries-{mode}.json"
        if dst.is_file():continue
        folder=SCREEN/"development/usual" if mode=="usual" else OUT/"development"/mode
        if not all((folder/f"match-{seed}.json").exists() for seed in SEEDS):continue
        r=summarize(folder);save(dst,r)
        print(mode,{k:v for k,v in r.items() if k!="defense"},flush=True)
