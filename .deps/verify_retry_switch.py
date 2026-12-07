"""Verify model decisions and native follow-up control after a failed first switch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io,json,sys
from contextlib import redirect_stdout
from audit_final_receptions import OUT
from compare_dribble_pursuit import CACHE
from delayed_pass_switch import briefing
from pass_defender_assignment import read
from match_store import load_match,save
from verify_evaluation import verify
def one(path):
    with redirect_stdout(io.StringIO()) as logs:verify(path,CACHE)
    result=json.loads(logs.getvalue().strip().splitlines()[-1]);g=load_match(path);rows=g["decisions"];cfg=g["features"]["delayed_pass_switch"];c=Counter()
    for i,r in enumerate(rows[:-1]):
        if r["reply"]!="w":continue
        cue=briefing(g,i)
        if cue is None:continue
        initial=read(rows,i,cfg["forecast"])
        retry=not(initial and initial["switch"])
        source=i-2 if retry else i
        if retry:assert i>=2 and rows[source]["reply"]=="w"
        target=read(rows,source,cfg["forecast"])["shirt"]
        before=r["state"]["active"];after=rows[i+1]["state"]["active"]
        c["retry" if retry else "initial"]+=1
        c["correct_retry" if retry else "correct_initial"]+=after==target
        c["changed_shirt"]+=before!=after
    return dict(result,observed=c)
def run(stage):
    folder=OUT/"full-delay";spec=json.loads((folder/"design.json").read_text())
    paths=[folder/stage/l/"retry_switch"/f"match-{s}.json" for l,seeds in spec["seeds"][stage].items() for s in seeds]
    assert all(p.exists() for p in paths)
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,paths))
    c=Counter()
    for r in results:c.update(r["observed"])
    save(folder/stage/"verified.json",dict(matches=len(results),decisions=sum(r["verified_decisions"] for r in results),switches=c,records=results))
    print(len(results),c,flush=True)
if __name__=="__main__":run(sys.argv[1])
