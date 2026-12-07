"""Track the same shirts through real switches and compare with a no-switch step from each saved state."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import native_controls,options

PARENT=ROOT/"runs/tinker-imitation/concession-risk/midfield-screen/switch-series-matches"
SOURCE=PARENT/"development/repeat"
OUT=PARENT/"switch-motion"
METRES=np.array([54.4,83.6])


def speeds(old,new):
    return np.linalg.norm((np.asarray(new["left_team"],float)-np.asarray(old["left_team"],float))*METRES,axis=1)*10


def run(seed):
    p=OUT/f"seed-{seed}.json"
    if p.exists():return
    g=load_match(SOURCE/f"match-{seed}.json");rr=g["decisions"];cfg=g["features"]
    design=json.loads((SOURCE/"switch-report.json").read_text())
    dest={c["frame"]+j:c["target"] for c in design["attempts"] if c["seed"]==seed for j in c["press_ticks"]}
    name,idx,_=native_controls(*options(cfg))
    steps=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,"render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for t,row in enumerate(rr):
                tap=row["reply"]=="w"
                if tap:
                    assert t in dest and state(obs,12,cfg)==row["state"]
                    snap=env.get_state()
                    idle,_,_,_=env.step(idx["idle"]);idle=idle[0]
                    env.set_state(snap)
                batch,_,done,_=env.step(idx[row["action"]]);new=batch[0]
                assert done==(t==3000)
                if tap:
                    assert state(new,12,cfg)==rr[t+1]["state"]
                    old=int(obs["active"]);active=int(new["active"])
                    shirts=np.flatnonzero(obs["left_team_active"]&new["left_team_active"]).tolist()
                    steps.append(dict(tick=t,previous=old,active=active,idle_active=int(idle["active"]),
                        target=dest[t],shirts=shirts,sticky=row["state"]["sticky"],after_sticky=rr[t+1]["state"]["sticky"],
                        actual=speeds(obs,new).tolist(),idle=speeds(obs,idle).tolist()))
                obs=new
            assert g["frames"]==3001 and state(obs,12,cfg)==g["final_state"]
        finally:env.close()
    save(p,dict(seed=seed,score=g["score"],switches=steps))


def describe(xs):
    a=np.asarray(xs)
    return dict(n=len(a),mean_mps=float(a.mean()),median_mps=float(np.median(a)),
                completely_stationary=int((a<.0001).sum()),under_005m=int((a<.5).sum()))


def summarize(seeds):
    rows=[r for s in seeds for r in json.loads((OUT/f"seed-{s}.json").read_text())["switches"]]
    groups={"previous":lambda r:[r["previous"]],"targeted_midfielder":lambda r:[r["target"]],
            "newly_controlled":lambda r:[r["active"]] if r["active"]!=r["previous"] else [],
            "just_released":lambda r:[r["previous"]] if r["active"]!=r["previous"] else [],
            "other_outfield":lambda r:[n for n in r["shirts"] if n not in (0,r["previous"],r["active"])]}
    summary={}
    for name,group in groups.items():
        vals={k:[r[k][n] for r in rows for n in group(r)] for k in ("actual","idle")}
        summary[name]={k:describe(v) for k,v in vals.items()}
        diff=np.array(vals["actual"])-vals["idle"]
        summary[name]["paired_mean_speed_difference_mps"]=float(diff.mean())
    counts=[sum(r["actual"][n]>=.5 for n in r["shirts"] if n!=0) for r in rows]
    report=dict(matches=len(seeds),native_switch_presses=len(rows),changed_shirt=sum(r["previous"]!=r["active"] for r in rows),
                everyone_still=sum(n==0 for n in counts),min_outfield_moving=min(counts),
                median_outfield_moving=float(np.median(counts)),groups=summary,
                metric="Unrounded headless engine displacement of the same shirt across a 0.1-second action. Moving threshold 5 cm per tick. For each actual w, restore the pre-action state and compare against idle, which keeps the held controls. Both columns in each group refer to exactly the same shirts.")
    save(OUT/"result.json",report);return report


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    seeds=sorted(int(p.stem.split("-")[-1]) for p in SOURCE.glob("match-*.json"))
    assert len(seeds)==20
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run,seeds))
    print(json.dumps(summarize(seeds)),flush=True)
