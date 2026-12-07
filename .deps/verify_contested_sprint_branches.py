"""Check held-out sprint ablations from kickoff against recorded native checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import json

from compare_pass_roles_in_matches import OUT as PRIOR
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from probe_contested_sprint import OUT


def verify(path):
    from football_loop import state
    g=load_match(path);fs=g["features"]
    cases=json.loads((OUT/"holdout"/path.name.replace("match-","seed-")).read_text())["records"]
    starts={r["tick"]:r for r in cases};verified=0
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for i,row in enumerate(g["decisions"][:max(starts,default=-1)+1]):
                if i in starts:
                    s=state(raw,12,fs);assert s==row["state"]
                    snap=env.get_state()
                    for name,a in starts[i]["arms"].items():
                        env.set_state(snap)
                        assert a["buttons"][0]==("R" if name=="release" else row["reply"])
                        for t,k in enumerate(a["buttons"],1):
                            result=env.step(ids[keys[k]])[0][0]
                            if str(t) in a["checks"]:
                                end=state(result,12,fs)
                                assert state_hash(end)==a["checks"][str(t)]
                            if t==1 and name=="release":assert "sprint" not in end["sticky"]
                        assert t==300 and a["goals"]==[x-y for x,y in zip(end["score"],s["score"])]
                        verified+=1
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
        finally:env.close()
    return dict(seed=g["seed"],positions=len(cases),branches=verified)


if __name__=="__main__":
    paths=sorted((PRIOR/"development/usual").glob("match-*.json"))
    assert len(paths)==20
    with ProcessPoolExecutor(max_workers=2) as pool:items=list(pool.map(verify,paths))
    save(OUT/"holdout-verified.json",items);print(sum(x["branches"] for x in items),"verified branches")
