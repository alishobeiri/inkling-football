"""Compare each new button to idle at the same native medium-game snapshots."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from football_loop import football,state
from match_store import load_match,save
from phase_controls import native_controls,options,KEEPER_RULES,RUN_RULES
from player_context import messages_at


def compare(env,snapshot,game,index,button,indices,sticky):
    row=game["decisions"][index]
    baseline=row["state"]["active"]
    entries={}
    for arm in ("idle",button):
        env.set_state(snapshot)
        obs,_,done,_=env.step(indices[arm])
        initial=obs[0]
        for tick in range(1,15):
            if done:break
            original=game["decisions"][index+tick//2]
            action=indices[original["action"]] if tick%2==0 else 0
            obs,_,done,_=env.step(action)
        last=obs[0]
        entries[arm]=(int(initial["active"]),bool(initial["sticky_actions"][sticky.index("keeper_rush")]),
                      np.array(last["left_team"]),list(map(int,last["score"])))
        if arm=="keeper_rush":
            assert entries[arm][1]
            obs,_,_,_=env.step(indices["release_keeper_rush"])
            assert not obs[0]["sticky_actions"][sticky.index("keeper_rush")]
    env.set_state(snapshot)
    unchanged,rushed,old,score0=entries["idle"]
    active,held,new,score=entries[button]
    delta=new-old
    outfield=[i for i in range(1,11) if i!=baseline and row["state"]["ours_active"][i]]
    return dict(seed=game["seed"],frame=row["frame"],prior_active=baseline,next_idle=unchanged,next_button=active,
                keeper_dx=round(float(delta[0,0]),4),largest_teammate_forward_difference=round(float(delta[outfield,0].max()),4),
                both_branches_same_score=score0==score,keeper_held_after_button=held,keeper_held_after_idle=rushed)


if __name__=="__main__":
    source=ROOT/"runs/reliability/pressure-controls/central-clearance"
    folder=ROOT/"runs/reliability/keeper-and-runs"
    features=json.loads((folder/"both/features.json").read_text())
    controls=options(features)
    name,idx,sticky=native_controls(*controls)
    assert len(idx)==26
    pairs={"keeper_rush":[],"switch":[]}
    for seed in (46,49,55,42,67,1703):
        ref=source if seed<1000 else ROOT/"runs/tinker-football/base"
        g=load_match(ref/f"match-{seed}.json")
        env=football.create_environment(env_name="11_vs_11_stochastic",representation="raw",
            other_config_options={"game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
                                  "render_resolution_x":960,"render_resolution_y":540})
        last_frame={k:-99 for k in pairs}
        try:
            obs=env.reset()[0]
            for i,row in enumerate(g["decisions"][:-10]):
                assert state(obs,12,features)==row["state"]
                system=messages_at(dict(g,features=features),i)[0]["content"]
                b="keeper_rush" if KEEPER_RULES in system else "switch" if RUN_RULES in system else None
                if b and len(pairs[b])<12 and row["frame"]-last_frame[b]>=35:
                    pairs[b].append(compare(env,env.get_state(),g,i,b,idx,sticky))
                    last_frame[b]=row["frame"]
                env.step(idx[row["action"]])
                obs=env.step(0)[0][0]
                if all(len(v)>=12 for v in pairs.values()):break
        finally:env.close()
        if all(len(v)>=12 for v in pairs.values()):break
    assert any(v["keeper_dx"]>.003 for v in pairs["keeper_rush"])
    assert any(v["next_button"]==v["prior_active"] and v["largest_teammate_forward_difference"]>.003 for v in pairs["switch"])
    save(folder/"native-button-check.json",pairs)
    for k,vals in pairs.items():
        print(k,len(vals),max(v["keeper_dx"] if k=="keeper_rush" else v["largest_teammate_forward_difference"] for v in vals))
