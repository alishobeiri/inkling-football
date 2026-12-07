"""Track receiver forecasts at observable input ticks and compare them with the target at foot contact."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np

from calibrate_native_pass_targets import OUT as FIT
from compare_clean_defenses import frozen_json
from grade_keeper_outlets_before_contact import OUT as KICKS
from hard_evals import check,read,signature,verified_game
from match_store import save
from native_pass_target import dist,geometry
from onside_passing import POWER
from pass_release_routes import route
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT,ranked_receivers


OUT=KICKS/"forecast-at-each-input"/"with-abstentions"
WEIGHTS=FIT/"target-estimator.npz"


def forecasts(rows,i,weights):
    s=rows[i]["state"]
    head=held_key(s)
    if head not in UNIT:
        return None
    x,mask,_,_=geometry(rows,i,"p")
    z=np.clip((x-weights["mean"])/weights["scale"],-7,7)
    probs=dist(z[None,:,:],mask[None,:],weights["w"])[0]
    learned=[int(v) for v in np.argsort(-probs,kind="stable")[:2]]
    current=rows[i]["reply"] if rows[i]["reply"] in UNIT else head
    def rank(key,offset):
        return [int(v[1]) for v in ranked_receivers(s,key,offset,54.4*POWER["p"])[:2]]
    held_route=route(s,head,"p")
    return dict(held=head,input=current,geometry=rank(head,4) if held_route else [],with_input=rank(current,0),learned=learned,
                keeper_probability=float(probs[0]),top_probability=float(probs[learned[0]]))


def inspect(job):
    name,path=job
    match=read(KICKS/name/path.name)
    g=verified_game(path.parent,match["seed"])
    check(match["source"]==signature(path),"Pass targets refer to another match")
    rows=g["decisions"]
    events=[]
    with np.load(WEIGHTS) as weights:
        for a in match["events"]:
            kick=a["kick"]
            if not kick or kick["target"] is None:
                continue
            first=a["tick"]
            last=kick["tick"]
            offsets={str(n):first+n for n in (0,2,4,6) if first+n<=last}
            offsets["contact"]=last
            guesses={}
            for label,t in offsets.items():
                if rows[t]["state"]["active"]!=a["passer"]:
                    continue
                view=forecasts(rows,t,weights)
                if view is not None:
                    guesses[label]=view
            original=guesses.get("0",{}).get("geometry",[])
            check((original[0] if original else None)==a["predicted"],"Different initial target forecast")
            events.append(dict(seed=g["seed"],tick=first,contact=last,label=kick["target"],guesses=guesses))
    return events


def summarize(rows):
    groups={}
    for e in rows:
        for label,now in e["guesses"].items():
            for kind in ("geometry","with_input","learned"):
                forecast=now[kind]
                truth=e["label"]
                c=groups.setdefault(label,{}).setdefault(kind,Counter())
                if not forecast:
                    c["abstentions"]+=1
                    continue
                c.update(available=1,correct=int(forecast[0]==truth),top_two=int(truth in forecast),
                         actual_keeper=int(truth==0),named_keeper=int(forecast[0]==0),correct_keeper=int(truth==0==forecast[0]))
                if e["guesses"].get("0",{}).get(kind):
                    base=e["guesses"]["0"][kind][0]
                    c.update(paired=1,request_correct=int(base==truth),current_correct=int(forecast[0]==truth))
    return groups


def main():
    groups={k:v for k,v in fixtures().items() if k in ("public","archived")}
    train={Path(p).name for paths in read(FIT/"design.json")["fixtures"].values() for p in paths}
    check(train.isdisjoint(p.name for paths in groups.values() for p in paths),"Transfer model saw evaluation fixtures")
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),weights=signature(WEIGHTS),
        fixture_manifest=signature(KICKS/"design.json"),method="Forecast at the request and fixed 0.2, 0.4 and 0.6 s "
        "updates while the original passer remains controlled and the recorded kick is still pending. Compare the "
        "held-heading route, the current directional input and a frozen receiver model trained on other games. "
        "All forecast features end at the input tick. The separate contact row is a hindsight timing diagnostic. "
        "Pair later updates with initial forecasts on the same kicks before comparing accuracy."))
    result={}
    with ProcessPoolExecutor(2) as pool:
        for name,paths in groups.items():
            while not all((KICKS/name/p.name).exists() for p in paths):
                sleep(15)
            events=[e for game in pool.map(inspect,[(name,p) for p in paths]) for e in game]
            result[name]=dict(matches=len(paths),physical_targets=len(events),stages=summarize(events))
            save(OUT/(name+"-forecasts.json"),events)
            save(OUT/"results.json",result)
            print(name,{k:{m:(a["correct"],a["available"],a["top_two"]) for m,a in v.items()}
                        for k,v in result[name]["stages"].items()},flush=True)


if __name__=="__main__":
    main()
