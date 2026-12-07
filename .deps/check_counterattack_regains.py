"""Follow the first recovery on the matched counterpress clips through its next two seconds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_actions import OUT,splits
from match_store import load_match,save


def recover(states):
    start=states[0]
    stop=next((i for i,s in enumerate(states) if s["score"]!=start["score"] or s["mode"]!="normal"),len(states))
    t=next((i for i,s in enumerate(states[1:min(51,stop)],1) if s["possession"][0]==0),None)
    if t is None:
        return {}
    n=states[t]["possession"][1];after=states[t+1:t+21]
    end=next((i for i,s in enumerate(after) if s["score"]!=start["score"] or
              s["mode"]!="normal" or s["possession"][0]==1),len(after))
    goal=any(s["score"][0]>start["score"][0] for s in after[:end+1])
    teammate=any(s["possession"][0]==0 and s["possession"][1]!=n for s in after[:end])
    return dict(regain_tick=t,regainer=n,attacking_half=states[t]["ball"][0]>0,
        kept_two_seconds_or_scored=end==len(after) or goal,teammate=teammate,goal=goal)


def replay(job):
    from football_loop import state
    path,name=job;root=OUT/name
    output=root/"first-regain"/path.name
    if output.is_file():
        return json.loads(output.read_text())
    cases=json.loads((root/("hosted-"+name)/path.name.replace("match-","seed-")).read_text())["records"]
    report={}
    if cases:
        c,=cases;t=c["tick"];g=load_match(path);fs=g["features"]
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for r in g["decisions"][:t]:
                    raw=env.step(ids[r["action"]])[0][0]
                initial=state(raw,12,fs);assert initial==g["decisions"][t]["state"]
                snap=env.get_state()
                for mode,arm in c["arms"].items():
                    env.set_state(snap);states=[initial]
                    for j,key in enumerate(arm["buttons"][:100],1):
                        raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                        if str(j) in arm["checks"]:
                            assert state_hash(s)==arm["checks"][str(j)]
                        states.append(s)
                    report[mode]=recover(states)
            finally:
                env.close()
    save(output,report);return report


if __name__=="__main__":
    name=sys.argv[1];root=OUT/name
    (root/"first-regain").mkdir(exist_ok=True)
    counts={k:Counter() for k in ("usual",name)}
    pairs=Counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(replay,[(p,name) for p in splits()["hosted"]]):
            if result:
                both=True
                for k,data in result.items():
                    counts[k]["starts"]+=1
                    both=both and bool(data)
                    if data:
                        counts[k]["regained"]+=1
                        counts[k].update({v:int(data[v]) for v in ("attacking_half","kept_two_seconds_or_scored","teammate","goal")})
                if both:
                    pairs["regained_in_both"]+=1
                    for k,data in result.items():
                        pairs[k+"_kept_two_seconds_or_scored"]+=data["kept_two_seconds_or_scored"]
    save(root/"first-regain.json",dict(counts=counts,matched_regains=pairs))
    print(name,counts,pairs,flush=True)
