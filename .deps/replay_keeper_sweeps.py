"""Test native goalkeeper rush timing against close central threats on matched medium games."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import scores,weights
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import native_controls,keys_for
from player_context import ACTION_KEYS
from tactical_context import xy

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=ROOT/"runs/tinker-imitation/keeper-sweep-replays"
HOLDS={"base":0,"rush_3":3,"rush_6":6,"rush_12":12}
HORIZON=100


def run(seed):
    path=OUT/f"seed-{seed}.json"
    if path.exists():return
    g=load_match(BASE/f"match-{seed}.json");rows=g["decisions"];cfg=dict(g["features"],keeper_rush={})
    info=cfg["demonstration_scout"];params=weights(info["path"],info["sha256"])
    name,indices,_=native_controls(False,False,True)
    mapping={k:indices[v] for k,v in keys_for(False,False,True).items()}
    cases=[];last=-100
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                s=row["state"];side,owner=s["possession"];bx,by=xy(s["ball"])
                vx,vy=xy(s["theirs_direction"][owner] if side==1 else s["ball_direction"])
                if (s["mode"]=="normal" and side!=0 and s["active"]!=0 and -.97<bx<-.63 and abs(by)<.28 and
                        (side==1 or vx<-.012) and i-last>=40 and i<len(rows)-HORIZON and len(cases)<12):
                    assert state(raw,12,cfg)==s
                    snap=env.get_state();before=s["score"];outcomes={}
                    keeper=xy(s["ours"][0]);me=xy(s["ours"][s["active"]])
                    facts=dict(ball_x=bx,width=abs(by),goalward_speed=-vx,loose=side==-1,beaten=me[0]-bx,
                               defender_gap=hypot(me[0]-bx,me[1]-by),
                               keeper_gap=hypot(keeper[0]-bx,keeper[1]-by),keeper_depth=1+keeper[0])
                    for label,length in HOLDS.items():
                        env.set_state(snap);cur=s;h=rows[max(0,i-4):i];released=False;recovered=None
                        for j in range(HORIZON):
                            normal=ACTION_KEYS[int(scores(measurements(cur,h),params).argmax())]
                            if length and j==0:
                                button="g"
                            elif length and not released and (j>=length or cur["possession"][0]==0 or cur["mode"]!="normal"):
                                button="G";released=True
                            else:button=normal
                            h=(h+[dict(state=dict(score=cur["score"]),reply=button)])[-4:]
                            new,_,done,_=env.step(mapping[button]);assert not done
                            cur=state(new[0],12,cfg)
                            if recovered is None and cur["possession"][0]==0:recovered=j+1
                        outcomes[label]=dict(score=cur["score"],recovered=recovered)
                    env.set_state(snap)
                    cases.append(dict(frame=i,facts=facts,score=before,outcomes=outcomes,
                                      recorded_score=rows[i+HORIZON]["state"]["score"]))
                    last=i
                batch,_,done,_=env.step(mapping[row["reply"]]);raw=batch[0]
                assert done==(i==3000)
            assert list(raw["score"])==g["score"]
        finally:env.close()
    save(path,dict(seed=seed,cases=cases));print(seed,len(cases),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    train=list(range(42,70));valid=list(range(1701,1721))
    save(OUT/"design.json",dict(training=train,validation=valid,actions=list(HOLDS),duration=HORIZON,
         selection="Close, central, moving or opponent-owned ball. Select from the observed field before checking the outcome.",
         continuation="Frozen goal-tuned scout. Every candidate plays the same 100 native ticks from the same saved state."))
    jobs=[s for i in range(len(valid)) for s in (*train[i*len(train)//len(valid):(i+1)*len(train)//len(valid)],valid[i])]
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run,jobs))
