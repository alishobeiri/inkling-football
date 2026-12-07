"""Compare native defensive interventions from the same position during medium attacks."""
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
from match_store import save
from phase_controls import native_controls,keys_for
from player_context import ACTION_KEYS
from tactical_context import xy

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=ROOT/"runs/tinker-imitation/defensive-buttons"
HOLDS={"c":("pressure","C",12),"b":("team_pressure","B",12),"g":("keeper_rush","G",8)}


def play(seed):
    path=OUT/f"seed-{seed}.json"
    if path.exists():return
    cfg=json.loads((BASE/"features.json").read_text())
    cfg.update(pressure={},defensive_switch={},keeper_rush={})
    frozen=cfg["demonstration_scout"]
    params=weights(frozen["path"],frozen["sha256"])
    action_set,indices,_=native_controls(True,True,True)
    controls={k:indices[v] for k,v in keys_for(True,True,True).items()}
    def choose(s,h):
        return ACTION_KEYS[int(scores(measurements(s,h),params).argmax())]
    def remember(h,s,key):
        return (h+[dict(state=dict(score=s["score"]),reply=key)])[-4:]
    cases=[];last=-200;history=[];baseline_scores=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":action_set,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg)
                baseline_scores.append(s["score"])
                native=choose(s,history)
                if (s["possession"][0]==1 and s["active"]!=0 and s["mode"]=="normal" and s["ball"][0]<-.40
                        and tick-last>=90 and tick<=2850 and len(cases)<10):
                    snap=env.get_state()
                    ball=xy(s["ball"]);me=xy(s["ours"][s["active"]])
                    keeper=xy(s["ours"][0]);velocity=xy(s["theirs_direction"][s["possession"][1]])
                    others=[xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
                            if i not in (0,s["active"]) and on]
                    cover=sum(x<ball[0]-.025 and abs(y-ball[1])<.25 for x,y in others)
                    facts=dict(ball_x=ball[0],width=abs(ball[1]),goalward_speed=-velocity[0],
                               beaten=me[0]-ball[0],distance=hypot(me[0]-ball[0],me[1]-ball[1]),
                               other_distance=min(hypot(x-ball[0],y-ball[1]) for x,y in others),cover=cover,
                               keeper_distance=hypot(keeper[0]-ball[0],keeper[1]-ball[1]))
                    outcomes={}
                    for first in ("base","c","b","w","g","t"):
                        env.set_state(snap);cur=s;h=history.copy()
                        recovered=None
                        for j in range(120):
                            button=choose(cur,h) if j else native if first=="base" else first
                            if j and first in HOLDS:
                                sticky,release,limit=HOLDS[first]
                                if sticky in cur["sticky"] and (j>=limit or cur["possession"][0]==0 or cur["mode"]!="normal"):
                                    button=release
                            h=remember(h,cur,button)
                            batch,_,done,_=env.step(controls[button])
                            assert not done
                            cur=state(batch[0],12,cfg)
                            if recovered is None and cur["possession"][0]==0:recovered=j+1
                        outcomes[first]=dict(score=cur["score"],recovered=recovered)
                    env.set_state(snap)
                    cases.append(dict(frame=tick,facts=facts,score=s["score"],outcomes=outcomes))
                    last=tick
                history=remember(history,s,native)
                batch,_,done,_=env.step(controls[native]);obs=batch[0]
                assert done==(tick==3000)
            for case in cases:
                assert case["outcomes"]["base"]["score"]==baseline_scores[case["frame"]+120]
        finally:env.close()
    save(path,dict(seed=seed,score=list(map(int,obs["score"])),cases=cases))
    print(seed,len(cases),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    train=list(range(3601,3633));valid=list(range(3633,3649))
    save(OUT/"design.json",dict(training=train,validation=valid,
         selection="Prospective open-play threats in our half. Decisions selected without future goals.",
         duration=120,actions=["base","c","b","w","g","t"],timings=HOLDS,
         objectives=["goals scored","goals conceded"],continuation="frozen goal-tuned scout in all branches"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[s for i in range(len(valid)) for s in (train[2*i],train[2*i+1],valid[i])]
        list(pool.map(play,jobs))
