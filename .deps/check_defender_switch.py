"""Compare switch and idle from exactly the same native defensive position."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from defensive_switch import native_controls, SWITCH_RULES
from football_loop import football,state
from match_store import load_match,save
from player_context import messages_at


def collect(source, out, seeds):
    features=json.loads((out/"goal-side/features.json").read_text())
    name,idx,sticky=native_controls(True,True)
    assert len(idx)==24 and sticky==native_controls(True)[2]
    samples=[]
    for seed in seeds:
        game=load_match(source/f"match-{seed}.json")
        env=football.create_environment(env_name="11_vs_11_stochastic",representation="raw",
            other_config_options={"game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
                                  "render_resolution_x":960,"render_resolution_y":540})
        last=-20
        try:
            obs=env.reset()[0]
            for i,row in enumerate(game["decisions"]):
                assert state(obs,12,game["features"])==row["state"]
                if row["frame"]-last>=12 and SWITCH_RULES in messages_at(dict(game,features=features),i)[0]["content"]:
                    snapshot=env.get_state()
                    entry=dict(seed=seed,frame=row["frame"],active=int(obs["active"]))
                    for control,id_ in (("idle",0),("w",idx["switch"])):
                        env.set_state(snapshot)
                        c,_,done,_=env.step(id_)
                        first=int(c[0]["active"])
                        if not done:
                            c,_,done,_=env.step(0)
                        entry[control]=[first,int(c[0]["active"])]
                    env.set_state(snapshot)
                    samples.append(entry)
                    last=row["frame"]
                c,_,done,_=env.step(idx[row["action"]])
                if not done:
                    c,_,done,_=env.step(0)
                obs=c[0]
                if done or len(samples)>=24:break
        finally:
            env.close()
        if len(samples)>=24:break
    different=sum(e["idle"][0]!=e["w"][0] for e in samples)
    assert different>0
    save(out/"native-button-check.json",dict(scenario="medium",samples=samples,
                                             changed_vs_idle=different))
    print(len(samples),"paired positions;",different,"distinct next controlled players",flush=True)


if __name__=="__main__":
    collect(ROOT/"runs/reliability/pressure-controls/central-clearance",ROOT/"runs/reliability/defender-switch",(46,49,55,67))
