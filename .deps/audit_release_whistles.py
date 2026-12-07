"""Separate the first changed pass in identical game states from later whistles in different trajectories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from compare_forward_onside import SOURCE
from match_store import load_match,save

def one(args):
    root,level,seed=args
    games={m:load_match(root/level/m/f"match-{seed}.json") for m in ("usual","guard")}
    refs={m:{e["decision"] for e in json.loads((root/"referee"/f"{level}-{m}-match-{seed}.json").read_text())["offsides"] if e["awarded_to"]==1} for m in games}
    a,b=(v["decisions"] for v in games.values())
    i=next((i for i,(x,y) in enumerate(zip(a,b)) if x["reply"]!=y["reply"]),None)
    if i is None:
        assert refs["usual"]==refs["guard"]
        return dict(level=level,seed=seed,counts={m:len(v) for m,v in refs.items()})
    assert a[i]["state"]==b[i]["state"] and b[i]["release_reply"]==a[i]["reply"]
    owner=a[i]["state"]["active"];result={}
    for m,g in games.items():
        rs=g["decisions"]
        for j in range(i+1,min(i+56,len(rs))):
            s=rs[j]["state"];side,shirt=s["possession"]
            if j-1 in refs[m]:tag="offside";break
            if s["mode"]!="normal" or s["score"]!=a[i]["state"]["score"]:tag="stoppage";break
            if side==1:tag="intercepted";break
            if side==0 and shirt!=owner:tag="completed";break
            if j>i+1 and rs[j]["reply"] in ("p","l","h","s"):
                from offside_attempt import initial_request
                if initial_request(rs,j):tag="new attack action";break
        else:tag="pending"
        result[m]=tag
    return dict(level=level,seed=seed,tick=i,first=result,counts={m:len(v) for m,v in refs.items()})
def run(label,stage):
    root=SOURCE/label/stage;seeds=json.loads((root.parent/"design.json").read_text())["seeds"][stage]
    tasks=[(root,l,s) for l,ss in seeds.items() for s in ss]
    with ProcessPoolExecutor(max_workers=2) as p:records=list(p.map(one,tasks))
    arms={}
    for m in ("usual","guard"):
        first=Counter(v["first"][m] for v in records if "first" in v);all_calls=sum(v["counts"][m] for v in records)
        arms[m]=dict(matches=len(records),common_state_passes=sum(first.values()),first_outcomes=first,total=all_calls,
                     other_calls=all_calls-first["offside"])
    save(root/"first-pass-whistles.json",dict(arms=arms,records=records));print(arms,flush=True)
if __name__=="__main__":run(*sys.argv[1:])
