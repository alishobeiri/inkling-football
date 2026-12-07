"""Test repeated native switch presses against a specific midfielder named before the first press."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from math import hypot
import json
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_scout import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import keys_for,native_controls
from single_player_switch import target_midfielder
from sampling_protocol import policy_id

RUN=ROOT/"runs/tinker-imitation"
PAIR=RUN/"goal-tuned-pair-distillation"
OUT=RUN/"concession-risk/midfield-screen/switch-sequences"
WINDOW=13
HORIZON=120
PLANS={"usual":(),"once":(0,),"immediate":(0,1,2,3),"one-tick-gap":(0,2,4,6),
       "two-tick-gap":(0,3,6,9),"three-tick-gap":(0,4,8,12)}


def snapshots(g):
    grouped={};last=-100
    for i,row in enumerate(g["decisions"][:-HORIZON]):
        s=row["state"]
        if s["possession"][0]==0 or s["mode"]!="normal":
            last=i
        if i%3!=g["seed"]%3:
            continue
        target=target_midfielder(s)
        if target is not None:
            grouped.setdefault(last,[]).append((i,target))
    rng=random.Random(7817+g["seed"])
    choices=[rng.choice(group) for group in grouped.values()]
    rng.shuffle(choices);chosen={}
    for tick,target in choices:
        if all(abs(tick-start)>=45 for start in chosen):
            chosen[tick]=target
            if len(chosen)==6:
                break
    return chosen


def run(seed,source):
    target=OUT/f"seed-{seed}.json"
    if target.exists():
        return
    g=load_match(source/f"match-{seed}.json");rows=g["decisions"]
    assert g["frames"]==len(rows)==3001 and g["finished"]
    cp=(PAIR/"sampler-checkpoint.txt").read_text().strip()
    assert json.loads((source/"settings.json").read_text())["sampler_checkpoint"]==cp
    replies=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert policy_id(cp,g["system_prompt"])==replies["policy"] and g["system_prompt"]==replies["system"]
    game=dict(features=g["features"],system_prompt=g["system_prompt"],view=12)
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)]
        return replies["keys"][messages(game,len(h))[-1]["content"]]
    selected=snapshots(g)
    name,indices,_=native_controls(False,True)
    codes={k:indices[a] for k,a in keys_for(False,True).items()}
    cases=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for tick,row in enumerate(rows):
                s=state(raw,12,g["features"])
                assert row["frame"]==tick and row["state"]==s
                if tick in selected:
                    dest=selected[tick];snap=env.get_state()
                    assert dest!=s["active"] and dest==target_midfielder(s)
                    outcomes={}
                    for plan,when in PLANS.items():
                        env.set_state(snap);cur=s;hist=rows[max(0,tick-4):tick]
                        obtained=None;sent=[];sequence=[s["active"]];regained=False;deep=False;attempting=True
                        for j in range(HORIZON):
                            if cur["mode"]!="normal" or cur["possession"][0]==0 or cur["score"]!=s["score"]:
                                attempting=False
                            tap=(attempting and obtained is None and j in when and cur["possession"][0]==1)
                            key="w" if tap else choose(cur,hist)
                            if tap:
                                sent.append(j)
                            hist=(hist+[dict(state=cur,reply=key)])[-4:]
                            new,_,done,_=env.step(codes[key]);assert not done
                            cur=state(new[0],12,g["features"])
                            if plan=="usual":
                                assert key==rows[tick+j]["reply"] and cur==rows[tick+j+1]["state"]
                            if j<WINDOW:
                                sequence.append(cur["active"])
                                if attempting and cur["active"]==dest and obtained is None and cur["possession"][0]!=0 and cur["mode"]=="normal":
                                    obtained=j+1
                            regained |= cur["possession"][0]==0
                            bx,by=cur["ball"][:2]
                            deep |= cur["possession"][0]==1 and hypot((1+bx)*54.4,by*83.6)<20
                        switches=[sequence[0]]
                        for player in sequence[1:]:
                            if player!=switches[-1]:
                                switches.append(player)
                        outcomes[plan]=dict(reached_at=obtained,presses=sent,active=sequence,
                            revisited=len(set(switches))<len(switches),regained=regained,deep=deep,
                            scored=cur["score"][0]-s["score"][0],conceded=cur["score"][1]-s["score"][1])
                    env.set_state(snap)
                    assert state(env.unwrapped.observation()[0],12,g["features"])==s
                    cases.append(dict(frame=tick,active=s["active"],target=dest,target_role=s["ours_roles"][dest],
                                      start_score=s["score"],outcomes=outcomes))
                new,_,done,_=env.step(indices[row["action"]])
                raw=new[0];assert done==(tick==3000)
            assert state(raw,12,g["features"])==g["final_state"]
        finally:
            env.close()
    save(target,dict(seed=seed,score=g["score"],cases=cases))


def summarize(seeds):
    result={p:Counter() for p in PLANS}
    for seed in seeds:
        for c in json.loads((OUT/f"seed-{seed}.json").read_text())["cases"]:
            single=c["outcomes"]["once"]["reached_at"] is not None
            for plan,r in c["outcomes"].items():
                q=result[plan];q["positions"]+=1
                got=r["reached_at"] is not None
                q["reached_target"]+=got
                q["rescued_after_single_missed"]+=got and not single
                q["lost_after_single_succeeded"]+=single and not got
                q["switch_presses"]+=len(r["presses"])
                q["returned_to_previous_shirt"]+=r["revisited"]
                q["arrived_ticks_sum"]+=r["reached_at"] or 0
                for k in ("regained","deep","scored","conceded"):
                    q[k]+=r[k]
    return result


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    cohorts=[("development",RUN/"opponent-pass-forecast/baseline",list(range(5541,5561))),
             ("confirmation",RUN/"kick-memory/baseline",list(range(6001,6021))),
             ("repeat",PAIR/"pass-outcomes/full-matches/baseline",list(range(6701,6721)))]
    save(OUT/"design.json",dict(plans=PLANS,cohorts={k:s for k,d,s in cohorts},window=WINDOW,horizon=HORIZON,
        target="Choose the midfielder with the shortest weighted route to the goal-side screen and the ball from current observations before any press. Match the exact shirt within 1.3 seconds. Up to six distinct opposing attacks per game, chosen without future outcomes. Compare no press, one press and up to four presses. Stop presses on success, regain or stoppage. The same frozen hosted player handles every other decision. Count these as paired diagnostic replays."))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for label,folder,seeds in cohorts:
            list(pool.map(partial(run,source=folder),seeds))
            r=summarize(seeds);save(OUT/f"{label}.json",r)
            print(label,{k:(v["positions"],v["reached_target"],v["conceded"]) for k,v in r.items()},flush=True)
