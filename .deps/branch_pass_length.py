"""Measure whether a short pass in place of an intended long delivery keeps the ball and changes goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import random
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_availability import INDEX
from concession_risk import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from pass_length import describe,options
from test_concession_briefings import briefing

OUT=ROOT/"runs/tinker-imitation/concession-risk/pass-length"
HORIZON=150


def run(job):
    group,seed=job;p=OUT/group/f"seed-{seed}.json"
    if p.exists():return
    game,tables=briefing("players-top20");h=[];groups={};start=0;rng=random.Random(seed+14681)
    def button(s,h):
        game["decisions"]=h+[dict(state=s)]
        a,b=messages(game,len(h));return tables[a["content"]][b["content"]]
    def advance(s,h,k):
        raw,_,done,_=env.step(INDEX[k]);return state(raw[0],12,game["features"]),(h+[dict(state=s,reply=k)])[-4:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            s=state(env.reset()[0],12,game["features"]);scores=[]
            for t in range(3001):
                scores.append(s["score"]);k=button(s,h);n=s["active"]
                if s["mode"]!="normal" or s["possession"][0]==1:start=t
                if t<3000-HORIZON and k in ("l","h"):
                    f=options(game["decisions"],len(h),k)
                    if f:
                        key=(start,n,k);seen,item=groups.get(key,(0,None))
                        if rng.randrange(seen+1)==0:item=(t,env.get_state(),s,h,f)
                        groups[key]=(seen+1,item)
                s,h,done=advance(s,h,k);assert done==(t==3000)
            scores.append(s["score"]);finished=s["score"]
            selected=[item for seen,item in groups.values()]
            if len(selected)>8:selected=rng.sample(selected,8)
            cases=[]
            for t,snap,obs,hist,f in sorted(selected,key=lambda e:e[0]):
                outcomes={}
                for k in (f["usual"],"p"):
                    env.set_state(snap);s=obs;h=hist;who=None;receipt_x=None;deep=False;loose=False
                    for j in range(HORIZON):
                        s,h,done=advance(s,h,k if j==0 else button(s,h));assert not done
                        if s["possession"][0]==1 and s["ball"][0]<-.55:deep=True
                        if j<40 and who is None:
                            side,holder=s["possession"]
                            if s["score"]!=obs["score"] or s["mode"]!="normal":who="restart"
                            elif side==1:who="opponent"
                            elif side==-1:loose=True
                            elif holder!=obs["active"]:who="teammate";receipt_x=s["ball"][0]
                            elif loose:who="passer"
                        if k==f["usual"]:assert s["score"]==scores[t+j+1]
                    outcomes[k]=dict(gf=s["score"][0]-obs["score"][0],ga=s["score"][1]-obs["score"][1],
                        receipt=who or "unresolved",progressive=receipt_x is not None and receipt_x-obs["ball"][0]>=.10,
                        opponent_deep=deep)
                cases.append(dict(tick=t,score=obs["score"],facts=f,normal=describe(f),reverse=describe(f,True),outcomes=outcomes))
        finally:env.close()
    save(p,dict(seed=seed,frames=3001,score=finished,cases=cases))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    sets=dict(train=list(range(9421,9501)),tune=list(range(9501,9533)),test=list(range(9533,9573)))
    save(OUT/"design.json",dict(seeds=sets,horizon=HORIZON,method="Sample up to eight choices per game without observing later goals. Compare a single short-pass key against the frozen actor's intended long or lofted pass on the same snapshot. For all remaining ticks use the identical hosted actor's reply for that branch's actual state. Record next observed recipient and subsequent goals for both. Keep the same game seed wholly in one split."))
    for group,seeds in sets.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(run,[(group,s) for s in seeds]))
        a=Counter();b=Counter()
        for seed in seeds:
            for c in json.loads((OUT/group/f"seed-{seed}.json").read_text())["cases"]:
                for count,k in ((a,c["facts"]["usual"]),(b,"p")):
                    v=c["outcomes"][k];count.update(windows=1,completed=v["receipt"]=="teammate",
                        deep=v["opponent_deep"],gf=v["gf"],ga=v["ga"],progressive=v["progressive"])
        save(OUT/f"{group}.json",dict(usual=a,short=b));print(group,a,b,flush=True)
