"""Locate where the stronger reference gains its scoring advantage on identical hard fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from statistics import median

from benchmark_reference_hard import OUT as BENCH
from compare_hard_buildup import one
from match_store import save
from play_crowded_warning import read

OUT=BENCH/"shot-creation"


def classify(frames,touches,widths):
    totals=Counter();shots=[];owner=None;third=box=False
    for frame,(mode,score,side,shirt,x0) in enumerate(frames):
        if mode:owner=None;continue
        if side<0:continue
        x=54.4*x0*(1 if side==0 else -1);y=abs(widths[frame]);team="our" if side==0 else "their"
        if side!=owner:third=box=False;owner=side
        if x>=18 and not third:totals[team+"_third_spells"]+=1;third=True
        if x>=37.9 and y<20.2 and not box:totals[team+"_box_spells"]+=1;box=True
    for t,ms,side,shirt,act,kind in touches:
        if act!=8 or kind or not 0<=t<len(frames):continue
        mode,score,_,_,x=frames[t];x=x*54.4*(1 if side==0 else -1);y=abs(widths[t]);team="our" if side==0 else "their"
        shots.append(dict(tick=t,side=side,shirt=shirt,distance=round(hypot(54.4-x,y),2),width=round(y,2),in_box=x>=37.9 and y<20.2,mode=mode))
        totals[team+"_physical_shots"]+=1
        if x>=37.9 and y<20.2:totals[team+"_in_box_shots"]+=1
    return dict(shot_function=8,totals=dict(totals),shots=shots)


def main():
    seeds=read(BENCH/"design.json")["seeds"];report={}
    with ProcessPoolExecutor(2) as pool:
        for agent in ("inkling","reference"):
            (OUT/agent).mkdir(exist_ok=True,parents=True)
            records=list(pool.map(one,[(s,agent,OUT.name) for s in seeds]));c=sum((Counter(r["totals"]) for r in records),Counter())
            rs=[s for r in records for s in r["shots"] if not s["side"]]
            report[agent]=dict(totals=c,median_our_shot_m=round(median(s["distance"] for s in rs),2))
    save(OUT/"report.json",report);print(report,flush=True)


if __name__=="__main__":main()
