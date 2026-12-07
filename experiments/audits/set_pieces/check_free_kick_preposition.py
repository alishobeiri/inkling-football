"""Measure whether the defender can move or switch before an opposing deep free kick."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from random import Random
from statistics import median
import json
import sys

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_counterattack_actions import OUT
from match_store import load_match,save
from restart_flight import opposing
from shot_preparation import metres
from test_cover_behind_keeper import archives

DEST=OUT/"free-kick-audit"/"setup-control"
if sys.argv[1:]==["fresh"]:
    DEST=DEST.parent/"setup-control-fresh"


def replay(path):
    from football_loop import state
    out=DEST/path.name
    if out.is_file():
        return json.loads(out.read_text())
    g=load_match(path);rows=g["decisions"];times=[]
    for i,r in enumerate(rows[:-35]):
        s=r["state"]
        if s["active"] and opposing(s) and (not i or not opposing(rows[i-1]["state"])):
            times.append(i)
    if not times:
        save(out,{});return {}
    t=Random(g["seed"]+7517).choice(times);s=rows[t]["state"];n=s["active"]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in rows[:t]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,g["features"])==s;snap=env.get_state()
            results={}
            for mode in ("usual","retreat","switch"):
                env.set_state(snap);current=s;end=None;release=None
                for age in range(30):
                    key=rows[t+age]["reply"]
                    if current["mode"]=="free_kick" and age<8:
                        if mode=="retreat":
                            key="4"
                        elif mode=="switch" and age==0:
                            key="w"
                    obs=env.step(ids[keys[key]])[0][0];after=state(obs,12,g["features"])
                    if mode=="usual":
                        assert after==rows[t+age+1]["state"]
                    if current["mode"]=="free_kick" and after["mode"]!="free_kick":
                        release=age+1
                        end=dict(active=current["active"],shirt_position=metres(current["ours"][n]),
                                 after_active=after["active"],after_position=metres(after["ours"][n]))
                        break
                    current=after
                results[mode]=dict(release=release,end=end)
        finally:
            env.close()
    record=dict(seed=g["seed"],tick=t,shirt=n,arms=results)
    save(out,record);return record


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    paths=list(archives())
    Random(87925).shuffle(paths);paths=paths[60:120] if sys.argv[1:]==["fresh"] else paths[:60]
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[r for r in pool.map(replay,paths) if r]
    usable=[r for r in records if all(a["release"] for a in r["arms"].values())]
    report=dict(matches=len(paths),eligible=len(records),kicked_before_3s=len(usable))
    for m in ("retreat","switch"):
        differences=[dist(r["arms"][m]["end"]["shirt_position"],r["arms"]["usual"]["end"]["shirt_position"]) for r in usable]
        report[m]=dict(different_shirt_before_kick=sum(r["arms"][m]["end"]["active"]!=r["arms"]["usual"]["end"]["active"] for r in usable),
            moved_original_shirt_over_05m=sum(v>.5 for v in differences),median_position_change_m=round(median(differences),2) if differences else None,
            different_release_time=sum(r["arms"][m]["release"]!=r["arms"]["usual"]["release"] for r in usable))
    report["median_time_available_s"]=median(r["arms"]["usual"]["release"] for r in usable)/10 if usable else None
    save(DEST/"summary.json",report);print(report,flush=True)
