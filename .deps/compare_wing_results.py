"""Explain full-match differences in wing trials using score and possession phases."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_inside_receptions import scan
from match_store import load_match,save
from passing_reward import passing_stats
from test_clearance_heading import CONTROLS,DEV,SOURCE


def match(path,i):
    g=load_match(path);rr=g["decisions"];goals,passes=scan(g,i);stats=Counter();phase=None;last=g["decisions"][0]["state"]["score"]
    for r in rr:
        s=r["state"];side,n=s["possession"];bx,by,_=s["ball"]
        if s["mode"]!="normal" or side==0 or s["score"]!=last:phase=None
        last=s["score"]
        if side!=1 or s["mode"]!="normal":continue
        if phase is None:
            phase=set();stats["opponent_possessions"]+=1
        for key,inside in (("possessions_in_our_box",(55+bx*54.4)<=16.5 and abs(by)*83.6<=20.16),
                            ("possessions_in_shooting_range",(55+bx*54.4)<=24 and abs(by)*83.6<=13)):
            if inside and key not in phase:phase.add(key);stats[key]+=1
    passing=passing_stats(g);stats.update(gf=g["score"][0],ga=g["score"][1],clean_wins=int(g["score"][0]>0 and g["score"][1]==0),
        wins=int(g["score"][0]>g["score"][1]),completed_passes=passing["completed"],inward_passes=len(passes),
        concessions_after_inward_pass=sum(bool(v["inward_passes"]) for v in goals))
    return stats


if __name__=="__main__":
    p=SOURCE.parent;source=[CONTROLS[int(s>=7600)]/f"match-{s}.json" for s in DEV]
    sources={"usual":source}
    for trial in ("inside-runner","winger-cover","inside-runner/coaching"):
        d=p/trial
        if not (d/"development.json").is_file():continue
        for mode in json.loads((d/"development.json").read_text()):
            if mode!="usual":sources[mode]=[d/"development"/mode/f"match-{s}.json" for s in DEV]
    rng=np.random.default_rng(8162);ix=rng.integers(0,len(DEV),size=(10000,len(DEV)))
    results={}
    for mode,paths in sources.items():
        rows=[match(f,i) for i,f in enumerate(paths,1)];totals=sum(rows,Counter())
        if mode=="usual":base=rows
        changes=np.array([r["ga"]-v["ga"] for r,v in zip(rows,base)])
        low,hi=np.percentile(changes[ix].mean(axis=1),[2.5,97.5])
        results[mode]=dict(totals=totals,matched_fixtures_fewer_conceded=int((changes<0).sum()),
            matched_fixtures_more_conceded=int((changes>0).sum()),ga_per_game_delta_95=[low,hi])
    save(p/"inside-runner/match-review.json",results);print(json.dumps(results),flush=True)
