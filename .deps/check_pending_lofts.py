"""Compare interrupting a newly pressed loft with the ordinary action on prospective defensive possessions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import hypot
import json
import random
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_availability import INDEX
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from player_context import messages_at
from test_recent_play import RECENT,config

OUT=RECENT.parent/"pending-loft"
SPAN=120


def play(job):
    seed,split=job;path=OUT/split/f"seed-{seed}.json"
    if path.exists():return
    game,answers=config("recent","defense-full");fs=game["features"];rng=random.Random(seed+63121)
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)];a,b=messages_at(game,len(h))
        return answers[a["content"]][b["content"]]
    def advance(s,h,k):
        raw,_,done,_=env.step(INDEX[k])
        return state(raw[0],12,fs),(h+[dict(state=s,reply=k)])[-7:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            s=state(env.reset()[0],12,fs);h=[];groups={};start=0;timeline=[]
            for tick in range(3001):
                timeline.append(s["score"]);k=choose(s,h);n=s["active"]
                if s["possession"][0]==1 or s["mode"]!="normal":start=tick
                if (h and h[-1]["reply"]=="h" and h[-1]["state"]["active"]==n and h[-1]["state"]["mode"]=="normal" and
                        h[-1]["state"]["possession"]==[0,n] and s["mode"]=="normal" and n and s["possession"]==[0,n] and
                        s["ball"][0]<-.2 and k!="p" and tick<3001-SPAN):
                    key=(start,n)
                    # The first reconsideration of this player's loft in the possession.
                    if key not in groups:
                        x,y=s["ours"][n][:2]
                        pressure=min(hypot((x-a)*54.4,(y-b)*83.6) for (a,b),on in zip(s["theirs"],s["theirs_active"]) if on)
                        groups[key]=(tick,s,h,k,env.get_state(),dict(backward=s["ours_direction"][n][0]<0,
                            box=s["ball"][0]*54.4< -37.9 and abs(s["ball"][1]*83.6)<20.16,within_4m=pressure<4,
                            usual=k,active=n,pressure_m=round(pressure,2)))
                s,h,done=advance(s,h,k);assert done==(tick==3000)
            timeline.append(s["score"]);final=s["score"];cases=[]
            selected=list(groups.values())
            if len(selected)>8:selected=rng.sample(selected,8)
            for tick,obs,h0,ordinary,snap,f in sorted(selected,key=lambda v:v[0]):
                outcomes={}
                for initial in (ordinary,"p"):
                    env.set_state(snap);s=obs;h=h0;who=None;first=None
                    for j in range(SPAN):
                        s,h,done=advance(s,h,initial if j==0 else choose(s,h));assert not done
                        if initial==ordinary:assert s["score"]==timeline[tick+j+1]
                        if who is None and j<40:
                            side,owner=s["possession"]
                            if s["mode"]!="normal" or s["score"]!=obs["score"]:who="restart"
                            elif side==1 or side==0 and owner!=f["active"]:
                                who="opponent" if side==1 else "teammate";first=j+1
                    outcomes[initial]=dict(receipt=who or "unresolved",first_touch=first,
                        ga=s["score"][1]-obs["score"][1],gf=s["score"][0]-obs["score"][0])
                cases.append(dict(tick=tick,facts=f,outcomes=outcomes))
        finally:env.close()
    save(path,dict(seed=seed,score=final,cases=cases))


def main():
    OUT.mkdir(exist_ok=True);groups=dict(development=list(range(9701,9733)),validation=list(range(9733,9781)))
    save(OUT/"design.json",dict(seeds=groups,horizon_ticks=SPAN,
        eligibility="First decision after this same outfield carrier pressed loft in open play inside our first 40% of the pitch, while still on the ball. Sample up to eight separate possessions per match before any outcome is examined. The native short-pass button can cancel a buffered loft. Both branches use the frozen recent-motion policy thereafter."))
    for split,seeds in groups.items():
        (OUT/split).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(play,[(s,split) for s in seeds]))
        counters={k:Counter() for k in ("all","inside_box","moving_back","under_pressure")}
        for seed in seeds:
            for c in json.loads((OUT/split/f"seed-{seed}.json").read_text())["cases"]:
                f=c["facts"];a=c["outcomes"][f["usual"]];b=c["outcomes"]["p"]
                for tag,applies in (("all",True),("inside_box",f["box"]),("moving_back",f["backward"]),("under_pressure",f["within_4m"])):
                    if applies:counters[tag].update(positions=1,usual_ga=a["ga"],alternative_ga=b["ga"],usual_gf=a["gf"],
                        alternative_gf=b["gf"],usual_receipts=a["receipt"]=="teammate",alternative_receipts=b["receipt"]=="teammate")
        save(OUT/f"{split}.json",counters);print(split,counters["all"],flush=True)


if __name__=="__main__":main()
