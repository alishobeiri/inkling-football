"""Check whether the observed heading helps distinguish kickable outlets from merely open teammates."""
from collections import Counter,defaultdict
import json
from math import hypot
from statistics import median

from branch_runner_or_carrier import LATEST,groups
from match_store import load_match,save
from passing_targets import held_key
from replay_risky_regains import OUT,tally
from tactical_context import xy
from turnover_steps import VECTORS


def relative_motion(s, aim):
    if aim is None:
        return "no target"
    u,v=xy(s["ours_direction"][s["active"]])
    speed=hypot(u,v)
    if speed*54.4<.12:
        return "nearly stationary"
    dx,dy=VECTORS[aim]
    alignment=(dx*u+dy*v)/(speed*hypot(dx,dy))
    return "moving toward outlet" if alignment>=.70 else "moving away from outlet" if alignment<0 else "moving across outlet"


def analyze(stage,files):
    bins=defaultdict(list)
    for p in files:
        result=json.loads((OUT/stage/p.name.replace("match","seed")).read_text())["records"]
        if not result:
            continue
        game=load_match(p)
        for r in result:
            s=game["decisions"][r["tick"]]["state"]
            f=r["facts"]
            motion=relative_motion(s,f["aim"])
            bins[motion].append(r)
            bins["heading aligned" if held_key(s)==f["aim"] else "different or no heading"].append(r)
            bins["challenger within 1.5 m" if f["gap"]<=1.5 else "challenger 1.5 to 3 m"].append(r)
    return {k:{m:tally(rs,m) for m in ("usual","clear","pass")} for k,rs in bins.items()}


if __name__=="__main__":
    import sys
    sets=groups()
    for stage in sys.argv[1:]:
        files={"four-goals":sorted(LATEST.glob("match-*.json")),"development":sets["train"][:40],"confirmation":sets["test"]}[stage]
        result=analyze(stage,files)
        save(OUT/(stage+"-geometry.json"),result)
        print(stage,{k:[v["pass"]["cases"],v["pass"]["intended"],v["pass"]["ga"],v["usual"]["ga"]] for k,v in result.items()},flush=True)
