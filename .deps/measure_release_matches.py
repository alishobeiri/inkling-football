"""Report paired score changes, first divergences and refereed possession outcomes for release-time re-aims."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from compare_forward_onside import OUT
from match_store import load_match,save

def examine(paths):
    base,guard=paths
    a,b=map(load_match,(base,guard))
    assert a["seed"]==b["seed"] and a["frames"]==b["frames"]==3001
    dif=next((i for i,(p,q) in enumerate(zip(a["decisions"],b["decisions"])) if p["reply"]!=q["reply"]),None)
    cues=[i for i,r in enumerate(b["decisions"]) if r.get("release_reply")]
    if dif is None:assert a["score"]==b["score"]
    else:
        assert dif in cues and a["decisions"][dif]["state"]==b["decisions"][dif]["state"]
        assert b["decisions"][dif]["release_reply"]==a["decisions"][dif]["reply"]
    return dict(level=base.parents[1].name,seed=a["seed"],usual=a["score"],new=b["score"],first=dif,
                cues=len(cues),changed=sum(b["decisions"][i]["release_reply"]!=b["decisions"][i]["reply"] for i in cues))
def run(stage,experiment=None):
    root=OUT if experiment is None else OUT.parent/experiment
    folder=root/stage;design=json.loads((root/"design.json").read_text())
    pairs=[(folder/l/"usual"/f"match-{s}.json",folder/l/"guard"/f"match-{s}.json") for l,seeds in design["seeds"][stage].items() for s in seeds]
    with ProcessPoolExecutor(max_workers=2) as pool:records=list(pool.map(examine,pairs))
    results={}
    for l in ("medium","hard","all"):
        c=Counter()
        for r in records:
            if l!="all" and r["level"]!=l:continue
            a,b=r["usual"],r["new"]
            c.update(fixtures=1,cues=r["cues"],changed=r["changed"],different_games=r["first"] is not None,
                     different_scores=a!=b,scored_more=b[0]>a[0],scored_less=b[0]<a[0],
                     conceded_more=b[1]>a[1],conceded_less=b[1]<a[1],add_clean_win=(b[0]>0 and b[1]==0) and not (a[0]>0 and a[1]==0),
                     lose_clean_win=(a[0]>0 and a[1]==0) and not (b[0]>0 and b[1]==0))
        results[l]=c
    save(folder/"paired-changes.json",dict(groups=results,records=records))
    print(results,flush=True)
if __name__=="__main__":run(*sys.argv[1:])
