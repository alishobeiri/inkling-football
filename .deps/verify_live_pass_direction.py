"""Inspect actual releases and recipients where two full hosted matches first diverged."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from attribute_native_offside_touches import replay_touches
from audit_pass_value_receivers import classify
from compare_release_direction_matches import SEEDS
from match_store import load_match,save
from measure_held_pass_directions import OUT
from passing_targets import held_key


def reception(path,g,t,j,tag):
    rows=g["decisions"]; states=[r["state"] for r in rows]+[g["final_state"]]
    lines=replay_touches(path,g,{t,j},True)
    normalized=[]
    for line in lines:
        parts=line.split()
        if parts[0]=="T" and t<=int(parts[1])<t+65:
            parts[1]=str(int(parts[1])-t);normalized.append(" ".join(parts))
    released=classify(dict(aim=held_key(states[t]),kick=rows[t]["reply"],shirt=tag["receiver"]),
                      states[t:t+66],normalized)
    after=states[min(len(states)-1,t+300)]["score"]
    released["goals_next_30s"]=[a-b for a,b in zip(after,states[t]["score"])]
    return released


def inspect(job):
    seed,mode=job
    d=OUT/"development";p=f"match-{seed}.json"
    paired=(OUT/"two-routes/development/routes" if mode=="routes" else d/"ground")
    a=load_match(d/"usual"/p);b=load_match(paired/p)
    for j,(left,right) in enumerate(zip(a["decisions"],b["decisions"],strict=True)):
        assert left["state"]==right["state"]
        if left["action"]==right["action"]:continue
        tag=right["target_comparison"]; t=tag["request"];assert t<j
        assert left["state"]["active"]==a["decisions"][t]["state"]["active"]
        aim=held_key(a["decisions"][t]["state"])
        assert {left["reply"],right["reply"]}=={aim,tag["original"]}
        ordinary=reception(d/"usual"/p,a,t,j,tag)
        return dict(seed=seed,tick=t,change=j,frame_horizon=min(300,len(a["decisions"])-t),
                    other_receiver=tag.get("other_receiver"),usual_held=left["reply"]==aim,
                    prompt_held=right["reply"]==aim,usual=ordinary,prompt=reception(paired/p,b,t,j,tag))
    return dict(seed=seed,change=None)


if __name__=="__main__":
    mode=sys.argv[1] if sys.argv[1:] else "ground"
    with ProcessPoolExecutor(max_workers=3) as pool:cases=list(pool.map(inspect,[(s,mode) for s in SEEDS["development"]]))
    counts={k:Counter() for k in ("usual","prompt")}
    for c in cases:
        if c["change"] is None:continue
        for key in counts:
            r=c[key];counts[key][r["outcome"]]+=1
    folder=OUT/"two-routes" if mode=="routes" else OUT
    save(folder/"live-contact-check.json",dict(counts=counts,cases=cases,method="Find the first differing action in each paired full match, require identical state up to it, then inspect the native ground kick and first control in both adaptive continuations. The predicted teammate in both arms is the target on the maintained heading."))
    print(counts,flush=True)
