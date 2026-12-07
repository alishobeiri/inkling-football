"""Match pre-reception alerts to the actual runner in archived goals, without using those outcomes as input."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from audit_final_receptions import OUT
from match_store import load_match,save
from pass_defender_assignment import read,released
def job(kv):
    path,goals=kv;g=load_match(Path(path));rows=g["decisions"]
    model=json.loads((OUT/"forecast.json").read_text());rs=[]
    for e in goals:
        ex=e["pass_play"]
        if not ex:continue
        i=ex["kick"]+1;runner=ex["runner"]
        info=read(rows,i,model)
        rs.append(dict(seed=g["seed"],file=path,level=e["level"],goal=e["goal"],tick=i,runner=runner,
            detected=released(rows,i) is not None,forecast=info,real_gap=ex["active_gap"],goal_delay=e["goal"]-i))
    return rs
if __name__=="__main__":
    cases=json.loads((OUT/"audit.json").read_text())["cases"]
    by={}
    for x in cases:by.setdefault(x["file"],[]).append(x)
    with ProcessPoolExecutor(max_workers=3) as pool:rs=[r for v in pool.map(job,by.items()) for r in v]
    c=Counter(n=len(rs))
    for r in rs:
        c["released"]+=r["detected"]
        v=r["forecast"]
        if not v:continue
        c.update(forecasts=1,correct=v["receiver"]==r["runner"],switch=v["switch"],hold=not v["switch"])
    save(OUT/"scoring-pass-coverage.json",dict(counts=c,events=rs));print(c,flush=True)
