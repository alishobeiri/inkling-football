"""Measure the short-pass release delay and the reliability of a live time-to-pressure cue."""
from collections import Counter
from math import dist,hypot
from statistics import median

from circulation import briefing
from match_store import load_match,save
from outlet_clock import closing_ticks
from tactical_context import xy
from test_circulation import OUT


def examine(folder):
    delays=[]
    alarm=Counter()
    cases=[]
    for path in sorted(folder.glob("match-*.json")):
        g=load_match(path)
        rows=g["decisions"]
        for i,r in enumerate(rows[:-10]):
            cue=briefing(g,i)
            if not cue:
                continue
            phase=cue[2]["phase"]
            s=r["state"]
            n=s["active"]
            if phase=="draw":
                t=closing_ticks(s)
                actual=None
                for h,f in enumerate(rows[i+1:i+7],1):
                    z=f["state"]
                    if z["mode"]!="normal" or z["score"]!=s["score"]:
                        break
                    near=min(dist(xy(z["ours"][n]),xy(q))*54.4 for q,on in zip(z["theirs"],z["theirs_active"]) if on)
                    if near<=1.8:
                        actual=h
                        break
                flag=t is not None and t<=6
                alarm["alert" if flag else "clear"]+=1
                if actual is not None:
                    alarm["contact_alert" if flag else "contact_clear"]+=1
                cases.append(dict(seed=g["seed"],tick=i,alert=flag,actual=actual,reply=r["reply"]))
            if phase not in ("draw","release","opening") or r["reply"]!="p":
                continue
            for h,nextrow in enumerate(rows[i+1:i+20],1):
                z=nextrow["state"]
                if z["mode"]!="normal" or z["score"]!=s["score"]:
                    break
                if z["possession"]!=[0,n]:
                    if z["possession"][0]==-1 and hypot(*xy(z["ball_direction"]))*54.4>.8:
                        delays.append(h)
                    break
    return dict(flights=len(delays),median_ticks=median(delays) if delays else None,
                upper_quartile=sorted(delays)[len(delays)*3//4] if delays else None,approach=alarm,cases=cases)


if __name__=="__main__":
    dest=OUT/"release-clock"
    dest.mkdir(exist_ok=True)
    results={stage:examine(OUT/stage/"draw") for stage in ("development","confirmation")}
    save(dest/"calibration.json",results)
    for stage,v in results.items():
        print(stage,{k:x for k,x in v.items() if k!="cases"},flush=True)
