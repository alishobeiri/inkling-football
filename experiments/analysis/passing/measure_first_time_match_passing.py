"""Count physical passes, completions and own-half giveaways in the paired full matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time

from match_store import load_match,save
from test_first_time_regain_outlet import OUT,SEEDS
from trace_native_concessions import scan


def analyze(path):
    native=path.parent/"native-passing"
    native.mkdir(exist_ok=True)
    contacts=scan((path,native))["touches"]
    g=load_match(path)
    states=[r["state"] for r in g["decisions"]]+[g["final_state"]]
    kicks=[e for e in contacts if e["team"]==0 and e["type"]=="kicked" and
           e["action"] in ("short pass","long pass","high pass") and 0<=e["tick"]<len(states)-1]
    totals=Counter()
    for j,e in enumerate(kicks):
        t=e["tick"];shirt=e["shirt"];s=states[t]
        if s["mode"]!="normal":
            continue
        totals["physical_passes"]+=1
        end=min(t+40,kicks[j+1]["tick"] if j+1<len(kicks) else len(states)-1,len(states)-1)
        for k in range(t+1,end+1):
            z=states[k]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            side,n=z["possession"]
            if side==1:
                totals["opponent_first"]+=1;break
            if side==0 and n!=shirt:
                totals["teammate_first"]+=1
                totals["forward_3m"]+=(z["ball"][0]-s["ball"][0])*54.4>=3
                break
    last_side=None;where=None
    for i,z in enumerate(states):
        if z["mode"]!="normal" or (i and z["score"]!=states[i-1]["score"]):
            last_side=None
            continue
        side=z["possession"][0]
        if side<0:
            continue
        if side==1 and last_side==0 and where<0:
            totals["own_half_giveaways"]+=1
        last_side=side
        if side==0:
            where=z["ball"][0]
    return path.parent.name,totals


def main(stage,root=OUT,seeds=SEEDS,alternative="early"):
    folder=root/stage
    jobs=[folder/m/f"match-{n}.json" for m in ("usual",alternative) for n in seeds[stage]]
    counts={"usual":Counter(),alternative:Counter()}
    active=set()
    with ProcessPoolExecutor(max_workers=2) as pool:
        while jobs or active:
            for path in jobs.copy():
                if len(active)>=2:
                    break
                if path.is_file():
                    active.add(pool.submit(analyze,path));jobs.remove(path)
            for f in active.copy():
                if f.done():
                    mode,result=f.result();counts[mode].update(result);active.remove(f)
            if jobs or active:
                time.sleep(2)
    save(root/(stage+"-native-passing.json"),dict(matches_per_arm=len(seeds[stage]),counts=counts,method=
        "Physical native open-play short, long and high pass contacts. Count the next different player to establish "
        "possession within four seconds before a stoppage, score change, or the next team pass. Count live changes "
        "from our possession to theirs by the ball position at our last controlled tick, ignoring unowned ticks."))
    print(stage,counts,flush=True)


if __name__=="__main__":
    if sys.argv[2:]==["loose"]:
        from test_loose_first_time_outlet import OUT as LOOSE,SEEDS as FIXTURES
        main(sys.argv[1],LOOSE,FIXTURES,"loose")
    else:
        main(sys.argv[1])
