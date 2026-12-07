"""Check actual offside whistles, completions and retained possession alongside defense in full matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from audit_final_receptions import OUT
from audit_referee_offsides import inspect
from actual_pass_results import sample
from measure_offside_possession import fixture,summary
from match_store import save

def measure(task):
    folder,level,arm,seed=task
    path=folder/level/arm/f"match-{seed}.json";dest=folder/"referee"/(level+"-"+arm+"-"+path.name)
    if not dest.exists():save(dest,inspect(path))
    _,_,passes=sample(task);_,_,_,c=fixture(task)
    return level,arm,seed,passes,c
def run(kind,stage):
    folder=OUT/("full-"+kind);spec=json.loads((folder/"design.json").read_text());mode=next(m for m in spec["arms"] if m!="usual")
    dest=folder/stage;(dest/"referee").mkdir(exist_ok=True)
    tasks=[(dest,l,m,s) for l,ss in spec["seeds"][stage].items() for s in ss for m in ("usual",mode)]
    assert all((dest/l/m/f"match-{s}.json").exists() for dest,l,m,s in tasks)
    pairs={};passes={l:{m:Counter() for m in ("usual",mode)} for l in spec["seeds"][stage]}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for l,m,s,p,c in pool.map(measure,tasks):
            pairs.setdefault((l,s),{})["usual" if m=="usual" else "guard"]=c
            passes[l][m].update(p)
    groups={l:summary({k:v for k,v in pairs.items() if l=="all" or k[0]==l}) for l in (*passes,"all")}
    save(dest/"passing-and-offsides.json",dict(candidate=mode,raw_pass_outcomes=passes,possession=groups))
    print(stage,{l:{m:(v["all_offsides"],v["reached_teammate"],v["pass_requests"]) for m,v in results.items()} for l,results in passes.items()},flush=True)
if __name__=="__main__":run(*sys.argv[1:])
