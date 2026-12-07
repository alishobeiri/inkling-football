"""Test switching at the first controllable tick of the same opposing free kicks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
import json
import sys

from check_free_kick_preposition import DEST as SETUP
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from shot_preparation import metres
from tactical_context import direction
from test_cover_behind_keeper import archives

OUT=SETUP.parent/"live-switch"
if sys.argv[1:]==["fresh"]:
    OUT=SETUP.parent/"live-switch-fresh"


def replay(path):
    from football_loop import state
    dest=OUT/path.name
    if dest.is_file():
        return json.loads(dest.read_text())
    old=json.loads((SETUP/path.name).read_text());result={}
    if old and old["arms"]["usual"]["release"]:
        t=old["tick"]+old["arms"]["usual"]["release"]
        g=load_match(path);rows=g["decisions"];s=rows[t]["state"]
        if t+40<len(rows) and s["mode"]=="normal" and s["possession"][0]==-1 and s["ball_direction"][0]<-.01:
            # Ball direction is available at kick time. The first actual receipt is used only to score the switch.
            future=next((j for j in range(t+1,t+40) if rows[j]["state"]["mode"]!="normal" or
                         rows[j]["state"]["score"]!=s["score"] or rows[j]["state"]["possession"][0]>=0),None)
            if future is not None and rows[future]["state"]["mode"]=="normal" and rows[future]["state"]["score"]==s["score"]:
                receipt=metres(rows[future]["state"]["ball"]);b=metres(s["ball"]);v=metres(s["ball_direction"])
                aim=direction((b[0]+10*v[0],b[1]+10*v[1]),metres(s["ours"][s["active"]]))
                with simulator_slot():
                    env,keys,ids=setup(g,path)
                    try:
                        raw=env.reset()[0]
                        for r in rows[:t]:
                            raw=env.step(ids[r["action"]])[0][0]
                        assert state(raw,12,g["features"])==s;snapshot=env.get_state();arms={}
                        for mode in ("usual","switch","aim_switch"):
                            env.set_state(snapshot);states=[]
                            for age in range(40):
                                key=rows[t+age]["reply"]
                                if mode=="switch" and age==0 or mode=="aim_switch" and age==1:
                                    key="w"
                                elif mode=="aim_switch" and age==0:
                                    key=aim
                                obs=env.step(ids[keys[key]])[0][0]
                                z=state(obs,12,g["features"]);states.append(z)
                                if mode=="usual":
                                    assert z==rows[t+age+1]["state"]
                            z=states[1];shirt=z["active"]
                            stop=next((i for i,v in enumerate(states) if v["mode"]!="normal" or v["score"]!=s["score"]),len(states))
                            first=next((v["possession"] for v in states[:stop] if v["possession"][0]>=0),None)
                            arms[mode]=dict(shirt_02s=shirt,distance_to_receipt_02s=round(dist(metres(z["ours"][shirt]),receipt),2),
                                first_owner=first,regain_4s=any(v["possession"][0]==0 for v in states[:stop]))
                    finally:
                        env.close()
                result=dict(seed=g["seed"],kick=t,receipt_in_ticks=future-t,original_shirt=s["active"],arms=arms)
    save(dest,result);return result


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    paths=[p for p in archives() if (SETUP/p.name).is_file()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases=[r for r in pool.map(replay,paths) if r]
    report={}
    for m in ("usual","switch","aim_switch"):
        arms=[r["arms"][m] for r in cases];reference=[r["arms"]["usual"] for r in cases]
        margins=[b["distance_to_receipt_02s"]-a["distance_to_receipt_02s"] for a,b in zip(arms,reference)]
        report[m]=dict(positions=len(cases),changed_shirt=sum(a["shirt_02s"]!=b["shirt_02s"] for a,b in zip(arms,reference)),
            at_least_3m_closer=sum(v>=3 for v in margins),at_least_3m_farther=sum(v<=-3 for v in margins),
            median_advantage_m=median(margins) if margins else None,first_owner_ours=sum(bool(a["first_owner"] and a["first_owner"][0]==0) for a in arms),
            regained_4s=sum(a["regain_4s"] for a in arms))
    save(OUT/"summary.json",report);print(report,flush=True)
