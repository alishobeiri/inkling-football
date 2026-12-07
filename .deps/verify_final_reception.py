"""Independently reproduce all native actions and retain actual switch outcomes from the tested policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io,json,sys
from contextlib import redirect_stdout
from audit_final_receptions import OUT
from compare_dribble_pursuit import CACHE
from match_store import load_match,save
from pass_defender_assignment import read,briefing
from verify_evaluation import verify

def one(path):
    with redirect_stdout(io.StringIO()) as output:verify(path,CACHE)
    result=json.loads(output.getvalue().strip().splitlines()[-1]);g=load_match(path);rs=g["decisions"];c=Counter()
    if "selective_pass_switch" in g["features"]:
        from selective_pass_switch import briefing as active_cue
        cfg=g["features"]["selective_pass_switch"]
    else:
        active_cue=briefing
        cfg=g["features"]["pass_defender_assignment"]
    for i,r in enumerate(rs[:-1]):
        if r["reply"]!="w":continue
        v=read(rs,i,cfg["forecast"])
        if not v or not v["switch"] or not active_cue(g,i):continue
        after=rs[i+1]["state"]["active"]
        c.update(requested=1,changed=after!=r["state"]["active"],arrived=after==v["shirt"])
    return dict(result,switches=c)
def run(kind,stage):
    folder=OUT/("full-"+kind);spec=json.loads((folder/"design.json").read_text());mode=next(m for m in spec["arms"] if m!="usual")
    tasks=[folder/stage/l/mode/f"match-{s}.json" for l,seeds in spec["seeds"][stage].items() for s in seeds]
    assert all(p.exists() for p in tasks)
    with ProcessPoolExecutor(max_workers=3) as pool:report=list(pool.map(one,tasks))
    c=Counter()
    for r in report:c.update(r["switches"])
    save(folder/stage/"verified.json",dict(matches=len(report),decisions=sum(r["verified_decisions"] for r in report),switches=c,records=report))
    print(kind,stage,len(report),c,flush=True)
if __name__=="__main__":run(*sys.argv[1:])
