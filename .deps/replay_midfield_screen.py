"""Restore the same attack and measure delaying, closing and switching to midfield help."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import hypot
import json
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from concession_risk import messages as risk_messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from midfield_screen import METRES,MIDFIELD,briefing,shape
from phase_controls import keys_for,native_controls
from test_match_shape import configure

OUT=ROOT/"runs/tinker-imitation/concession-risk/midfield-screen/position-replays"
HORIZON=150
WINDOW=12


def run(seed):
    dest=OUT/f"seed-{seed}.json"
    if dest.is_file():
        return
    game,answers=configure("risk")
    name,indices,_=native_controls(False,True)
    buttons={k:indices[a] for k,a in keys_for(False,True).items()}
    def usual(s,h):
        game["decisions"]=h+[dict(state=s)]
        system,prompt=risk_messages(game,len(h))
        return answers[system["content"]][prompt["content"]]
    def step(s,h,key):
        raw,_,done,_=env.step(buttons[key])
        return state(raw[0],12,game["features"]),(h+[dict(state=s,reply=key)])[-4:],done
    def trial(key,s,h,mode,j):
        if mode=="usual" or j>=WINDOW:
            return key
        if mode=="switch" and j==0:
            return "w"
        cue=briefing(s,h,True)
        if cue is None:
            return key
        menu=cue[1]
        if mode=="close":
            return next(k for k,txt in menu.items() if txt=="close the carrier")
        return next(k for k,txt in menu.items() if txt in
                    ("screen in front of our centre-backs","stay connected to the back line"))
    rng=random.Random(51529+seed)
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,game["features"])
            h=[];possible=defaultdict(list);scores=[];last={}
            for tick in range(3001):
                scores.append(s["score"])
                if tick%4==seed%4 and tick<3000-HORIZON:
                    cue=briefing(s,h,True)
                    if cue:
                        group="midfielder" if s["ours_roles"][s["active"]] in MIDFIELD else "switch available" if "w" in cue[1] else "back line"
                        if tick-last.get(group,-100)>=40:
                            possible[group].append((tick,env.get_state(),s,h,cue[0]));last[group]=tick
                s,h,done=step(s,h,usual(s,h))
                assert done==(tick==3000)
            scores.append(s["score"]);cases=[]
            for group,locations in possible.items():
                for tick,snapshot,start,h0,text in rng.sample(locations,min(2,len(locations))):
                    outs={}
                    plans=["usual","contain","close"]+(["switch"] if group=="switch available" else [])
                    for plan in plans:
                        env.set_state(snapshot)
                        assert state(env.unwrapped.observation()[0],12,game["features"])==start
                        s=start;h=h0;regained=False;shot_zone=False;screened=0;off_ball=0;changed=None;mid_control=None
                        first=None
                        for j in range(HORIZON):
                            key=trial(usual(s,h),s,h,plan,j)
                            if j==0:
                                first=key
                            s,h,done=step(s,h,key)
                            assert not done
                            if plan=="usual":
                                assert s["score"]==scores[tick+j+1]
                            if j<5 and s["active"]!=start["active"] and changed is None:
                                changed=j+1;mid_control=s["ours_roles"][s["active"]] in MIDFIELD
                            regained|=s["possession"][0]==0
                            if s["possession"][0]==1:
                                bx,by=s["ball"][:2]
                                shot_zone |= hypot((1+bx)*METRES,by*83.6)<20
                            facts=shape(s)
                            if facts:
                                off_ball+=1;screened+=facts["screened"]
                        outs[plan]=dict(first=first,scored=s["score"][0]-start["score"][0],
                            conceded=s["score"][1]-start["score"][1],regained=regained,
                            opponent_with_ball_in_20m=shot_zone,screened_ticks=screened,carrier_ticks=off_ball,
                            switch_in_five_ticks=changed,next_was_midfielder=mid_control)
                    cases.append(dict(frame=tick,role=group,prompt=text,plans=outs))
        finally:
            env.close()
    save(dest,dict(seed=seed,cases=cases))


def report(seeds):
    groups=defaultdict(lambda:defaultdict(Counter))
    for seed in seeds:
        for c in json.loads((OUT/f"seed-{seed}.json").read_text())["cases"]:
            for mode,plan in c["plans"].items():
                totals=groups[c["role"]][mode];totals["positions"]+=1
                for k in ("scored","conceded","regained","opponent_with_ball_in_20m","screened_ticks","carrier_ticks"):
                    totals[k]+=plan[k]
                totals["control_moved_to_midfielder_within_five_ticks"]+=plan["next_was_midfielder"] is True
    return groups


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for label,seeds in (("development",list(range(7411,7435))),("confirmation",list(range(7435,7471)))):
        save(OUT/f"{label}-design.json",dict(seeds=seeds,branch_ticks=WINDOW,horizon_ticks=HORIZON,
            method="Choose positions by role and clock without reading future outcomes. Restore each attack and compare the usual hosted policy with scripted alternatives for at most 12 ticks, then return to the same hosted policy. Never count these diagnostic interventions as Inkling matches."))
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(run,seeds))
        result=report(seeds);save(OUT/f"{label}.json",result)
        print(label,json.dumps(result),flush=True)
