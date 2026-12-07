"""Check whether the first touch could have changed known home-half concessions."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json

from audit_first_hard_concessions import folders,OUT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_first_touch import situation
from match_store import load_match,save


def test(job):
    from football_loop import state
    path,e=job;g=load_match(path);rows=g["decisions"];receipt=e["first"];starts={};goal=e["goal"]
    for t in range(max(0,receipt-10),receipt+1):
        if rows[t].get("target_comparison"):continue
        f=situation(rows,t,rows[t]["reply"])
        if f:starts[f["phase"]]=(t,f)
    out=dict(seed=e["seed"],goal=goal,turnover_tick=e["end"],windows=[])
    if not starts:return out
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0];j=0
            for t,f in sorted(starts.values(),key=lambda v:v[0]):
                while j<t:
                    raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                assert state(raw,g["view"],g["features"])==rows[t]["state"]
                snap=env.get_state();arms={}
                end=min(len(rows),goal+10)
                for k in dict.fromkeys(f["opts"].values()):
                    env.set_state(snap)
                    for p in range(t,end):
                        key=k if p==t else rows[p]["reply"]
                        last=env.step(ids[keys[key]])[0][0]
                    arms[k]=[int(x)-y for x,y in zip(last["score"],rows[t]["state"]["score"])]
                    if k==rows[t]["reply"]:assert arms[k]==[x-y for x,y in zip(
                        (rows[end]["state"] if end<len(rows) else g["final_state"])["score"],rows[t]["state"]["score"])]
                out["windows"].append(dict(t=t,phase=f["phase"],x=f["x"],options=f["opts"],arms=arms))
                env.set_state(snap)
        finally:env.close()
    return out


if __name__=="__main__":
    for group,ds in folders().items():
        ps={int(f.stem[6:]):f for d in ds for f in d.glob('match-*.json')}
        events=[e for e in json.loads((OUT/(group+"-goals.json")).read_text())["events"] if "first" in e]
        with ProcessPoolExecutor(max_workers=3) as pool:rs=list(pool.map(test,[(ps[e["seed"]],e) for e in events]))
        a=Counter(total=len(rs),eligible=sum(bool(r["windows"]) for r in rs),
                  any_prevented=sum(any(v[1]==0 for w in r["windows"] for v in w["arms"].values()) for r in rs))
        save(OUT/(group+"-known-first-touch.json"),dict(stats=a,cases=rs))
        print(group,a,flush=True)
