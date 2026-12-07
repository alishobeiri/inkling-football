"""Count distinct actual releases and goals that Inkling could receive a warning about in time."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import median

from audit_running_balls import fixtures
from fit_shooting_lane import LOOKAHEAD,OUT,release
from match_store import load_match,save
from shooting_lane import cue


def check(path):
    calibration=json.loads((OUT/"calibration.json").read_text())
    cfg=dict(calibration["config"],use_aim=calibration["use_aim"])
    game=load_match(path)
    rows=game["decisions"]+[dict(state=game["final_state"])]
    records=[]
    for i in range(1,len(rows)):
        value=release(rows,i)
        if value is None:
            continue
        comparison=rows[i-1]["state"]
        leads={m:[] for m in ("block","press")}
        for j in range(i-1,max(-1,i-LOOKAHEAD-1),-1):
            s=rows[j]["state"]
            if s["mode"]!="normal" or s["possession"]!=comparison["possession"] or s["score"]!=comparison["score"]:
                break
            for mode in leads:
                if cue(s,dict(cfg,mode=mode)) is not None:
                    leads[mode].append(i-j)
        goal=None
        for j in range(i+1,min(len(rows),i+35)):
            s=rows[j]["state"]
            if s["score"][1]>comparison["score"][1]:
                goal=j
                break
            if s["mode"]!="normal" or s["score"]!=comparison["score"] or s["possession"][0]==0:
                break
        records.append(dict(seed=game["seed"],release=i,goal=goal,leads={m:max(v,default=0) for m,v in leads.items()}))
    return records


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[r for group in pool.map(check,fixtures()) for r in group]
    stats={}
    for name in ("block","press"):
        enabled=[r for r in rows if r["leads"][name]>0]
        stats[name]=dict(releases=len(rows),actionable=len(enabled),median_lead_seconds=median(r["leads"][name] for r in enabled)/10,
                         goals_with_warning=len({(r["seed"],r["goal"]) for r in enabled if r["goal"] is not None}))
    save(OUT/"release-audit.json",dict(results=stats,releases=rows))
    print(stats,flush=True)
