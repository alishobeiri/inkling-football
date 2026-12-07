"""Replay goalkeeper clearances and check which native release timings avoid an immediate goal."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from keeper_distribution import report
from match_store import load_match, save
from player_context import ACTION_KEYS

RUN = ROOT/"runs/tinker-imitation/scout-corrected"
SEQUENCES = {"hold": "5"*12,"shoot":"s"*5,"short":"p"*5,"through":"l"*5,"loft":"h"*5,
             "aim 1 then loft":"Ahhhh","aim 4 then loft":"AAAAhhhh","aim 7 then short":"AAAAAAApppp",
             "aim 7 then loft":"AAAAAAAhhhh","aim 12 then shoot":"AAAAAAAAAAAAssss"}


def probe(seed):
    game=load_match(RUN/"all"/f"match-{seed}.json")
    rows=game["decisions"];cfg=game["features"]
    events=[]
    for i,row in enumerate(rows):
        if row["state"]["active"]!=0 or row["state"]["possession"]!=[0,0] or not report(row["state"]):
            continue
        if not events or i-events[-1]>60:
            events.append(i)
    design={}
    for event in events:
        for lead in (0,8,20):
            idx=max(0,event-lead)
            if len(rows)-idx>65 and rows[idx]["state"]["active"]==0:
                design.setdefault(idx,[]).append((event,lead))
    results=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for i,r in enumerate(rows):
                if i in design:
                    assert state(obs,12,cfg)==r["state"]
                    snap=env.get_state()
                    for event,lead in design[i]:
                        lane=report(dict(r["state"],possession=[0,0]))
                        if lane:
                            aim="9" if "upper diagonal" in lane else "3"
                        else:
                            aim="9" if r["state"]["ball"][1]<0 else "3"
                        before=r["state"]["score"]
                        for name,script in {"recorded":"",**SEQUENCES}.items():
                            env.set_state(snap)
                            for j in range(60):
                                key=script[j].replace("A",aim) if j<len(script) else rows[i+j]["reply"]
                                batch,_,done,_=env.step(ACTION_KEYS.index(key))
                                current=batch[0]
                                assert not done
                                if list(current["score"])!=before:
                                    break
                            score=list(map(int,current["score"]))
                            if name=="recorded":
                                assert score==rows[i+j+1]["state"]["score"]
                            results.append(dict(seed=seed,frame=i,lead=lead,sequence=name,elapsed=j+1,
                                 conceded=score[1]-before[1],scored=score[0]-before[0],
                                 ball_x=float(current["ball"][0])))
                    env.set_state(snap)
                batch,_,done,_=env.step(ACTION_KEYS.index(r["reply"]))
                obs=batch[0]
            assert done and list(obs["score"])==game["score"]
        finally:
            env.close()
    save(RUN/"keeper-probes"/f"seed-{seed}.json",results)
    print(seed,len(events),len(results),flush=True)


if __name__=="__main__":
    (RUN/"keeper-probes").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(probe,map(int,sys.argv[1:])))
