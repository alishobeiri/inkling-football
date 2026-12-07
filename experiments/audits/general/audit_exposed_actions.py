"""Ask the original policy what it would press on the exact states shown to the revised player."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from branch_runner_or_carrier import CACHE
from evaluate_inkling import DecisionCache
from exposed_recovery import first_touch,messages
from match_store import load_match,save
from player_context import messages_at


def audit(folder):
    records=[]
    first=[]
    for p in sorted(folder.glob("match-*.json")):
        game=load_match(p)
        fs=game["features"].copy()
        fs.pop("exposed_recovery")
        base=dict(game,features=fs)
        paired=load_match(folder.parent/"regular"/p.name)
        for i,(r,b) in enumerate(zip(game["decisions"],paired["decisions"])):
            assert b["state"]==r["state"]
            if b["reply"]!=r["reply"]:
                assert messages(game,i) is not None
                first.append(dict(seed=game["seed"],tick=i,original=b["reply"],actual=r["reply"]))
                break
        for i,r in enumerate(game["decisions"]):
            f=first_touch(game["decisions"],i)
            if not f or not (cue:=messages(game,i)):
                continue
            a,b=messages_at(base,i)
            records.append(dict(seed=game["seed"],tick=i,actual=r["reply"],old_system=a["content"],
                                old_text=b["content"],shown=cue[1]["content"],facts=f))
    cache=DecisionCache(CACHE,"",(folder/"sampler-checkpoint.txt").read_text().strip())
    try:
        queries=sorted({(r["old_text"],r["old_system"]) for r in records})
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies=dict(zip(queries,pool.map(lambda q:cache.choose(*q),queries),strict=True))
    finally:
        cache.db.close()
    changed=Counter()
    for r in records:
        r["original"]=replies[r.pop("old_text"),r.pop("old_system")]
        if r["actual"]!=r["original"]:
            changed[r["original"]+" to "+r["actual"]]+=1
    result=dict(cases=len(records),changed=sum(changed.values()),transitions=changed,first_differences=first,records=records)
    save(folder.parent/"same-state-action-audit.json",result)
    print(len(records),result["changed"],len(first),flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
