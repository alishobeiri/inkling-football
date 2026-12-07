"""Compare replay labels and genuine Inkling continuations from identical defensive positions."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from probe_hard_first_touch import HORIZON,branch
from test_first_touch_danger_matches import STUDY,SEEDS as HOLD
from test_hard_first_touch import EVAL,SEEDS,OUT


def observed(rows,i,terminal):
    a=rows[i]["state"];end=rows+[dict(state=terminal)]
    streak=0;secure=lost=teammate=False
    for row in end[i+1:i+21]:
        s=row["state"]
        if s["score"]!=a["score"] or s["mode"]!="normal":break
        team,shirt=s["possession"]
        lost|=team==1
        teammate|=not lost and team==0 and shirt!=a["active"]
        streak=streak+1 if team==0 and not lost else 0
        secure|=streak>=6
    gf,ga=(b-v for b,v in zip(end[i+HORIZON]["state"]["score"],a["score"]))
    return dict(gf=gf,ga=ga,lost=lost,secure=secure,teammate=teammate)


def collect(job):
    from football_loop import state
    path,alternatives,group=job
    game=load_match(path);rows=game["decisions"];selected={}
    for mode,alt_path in alternatives:
        other=load_match(alt_path);rs=other["decisions"]
        i=next((i for i,(a,b) in enumerate(zip(rows,rs,strict=True)) if a["reply"]!=b["reply"]),None)
        if i is None or i+HORIZON>=len(rows):continue
        assert rows[i]["state"]==rs[i]["state"]
        key=rs[i]["reply"];tag=rs[i]["target_comparison"]
        assert tag["original"]==rows[i]["reply"] and tag["move"]==key
        extra=sum(1 for r in rs[i+1:i+HORIZON] if
                  (r.get("target_comparison",{}).get("hard_first_touch") or
                   r.get("target_comparison",{}).get("first_touch_danger")) and
                  r["reply"]!=r["target_comparison"]["original"])
        if extra:continue
        outcomes=observed(rs,i,other["final_state"])
        if (i,key) in selected:
            assert outcomes==selected[i,key]["reactive"]
            selected[i,key]["modes"].append(mode)
            continue
        selected[i,key]=dict(group=group,seed=game["seed"],frame=i,usual=rows[i]["reply"],alternative=key,
            kind=tag["kind"],state_hash=state_hash(rows[i]["state"]),modes=[mode],reactive=outcomes,
            usual_outcomes=observed(rows,i,game["final_state"]))
    if not selected:return []
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];j=0
            for (i,key),record in sorted(selected.items()):
                while j<i:
                    raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                assert state(raw,game["view"],game["features"])==rows[i]["state"]
                snap=env.get_state()
                baseline,end=branch(env,keys,ids,game,i,record["usual"])
                assert all(baseline[k]==v for k,v in record["usual_outcomes"].items())
                assert state(end,game["view"],game["features"])==rows[i+HORIZON]["state"]
                env.set_state(snap)
                stale,_=branch(env,keys,ids,game,i,key)
                record["archived_continuation"]={k:stale[k] for k in record["reactive"]}
                env.set_state(snap)
        finally:env.close()
    return list(selected.values())


if __name__=="__main__":
    tasks=[]
    for group,seeds in [*SEEDS.items(),("independent",HOLD)]:
        folder=STUDY if group=="independent" else EVAL/group
        modes=("touch","stride","no_escape") if group=="independent" else ("touch",)
        for seed in seeds:
            file=f"match-{seed}.json"
            tasks.append((folder/"usual"/file,[(m,folder/m/file) for m in modes],group))
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[r for rows in pool.map(collect,tasks) for r in rows]
    differences=Counter();counts=Counter()
    for r in records:
        actual,archive=r["reactive"],r["archived_continuation"]
        for k in actual:differences[k]+=actual[k]!=archive[k]
        counts.update(cases=1,any_disagreement=actual!=archive,
                      different_goal_difference=actual["gf"]-actual["ga"]!=archive["gf"]-archive["ga"])
    save(OUT/"reactive-training-examples.json",dict(counts=counts,differing_labels=differences,examples=records))
    print(counts,differences,flush=True)
