"""Replay the first opponent receipt after a turnover and test how to stop that counterattack."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_scout import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from phase_controls import keys_for,native_controls
from sampling_protocol import policy_id
from tactical_context import xy

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
PAIR=BASE.parent/"goal-tuned-pair-distillation"
OUT=PAIR/"counterpress-after-turnovers"
PROGRAMS={"base":("",0),"personal_18":("c",18),"teammate_12":("b",12),"teammate_30":("b",30),"both_18":("bc",18)}
HORIZON=240


def play(seed):
    path=OUT/f"seed-{seed}.json"
    if path.exists():return
    rank=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert rank["policy"]==policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),rank["system"])
    cfg=json.loads((BASE/"features.json").read_text());cfg["pressure"]={}
    game=dict(view=12,features=cfg,system_prompt=rank["system"])
    aset,indices,_=native_controls(True,False,False)
    native={k:indices[v] for k,v in keys_for(True).items()}
    def usual(s,h):
        game["decisions"]=h+[dict(state=s)]
        return rank["keys"][messages(game,len(h))[-1]["content"]]
    def step(s,h,k):
        observations,_,done,_=env.step(native[k])
        return state(observations[0],12,cfg),(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":aset,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,cfg);h=[];last_us=-1000;last=-1000;previous=-1;cases=[];series=[]
            for i in range(3001):
                series.append(s["score"])
                side,owner=s["possession"];bx,by=xy(s["ball"]);n=s["active"]
                if s["mode"]!="normal":last_us=-1000
                elif side==0:last_us=i
                if (s["mode"]=="normal" and side==1 and owner!=0 and previous!=1 and n!=0 and
                    i-last_us<=24 and i-last>=HORIZON and -.35<bx<.87 and i<3000-HORIZON):
                    mx,my=xy(s["ours"][n])
                    cover=[xy(p) for k,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and k not in (0,n)]
                    facts=dict(ball_x=bx,width=abs(by),gap=hypot(mx-bx,my-by),goal_side=mx<bx,
                               teammate_gap=min(hypot(x-bx,y-by) for x,y in cover),behind_ball=sum(x<bx for x,y in cover))
                    snapshot=env.get_state();outcomes={}
                    for program,(keys,duration) in PROGRAMS.items():
                        env.set_state(snapshot);cur=s;hist=h.copy();recovered=None;recover_x=None;deep=False;ended=False
                        for j in range(HORIZON):
                            ended |= (j>=duration or cur["mode"]!="normal" or cur["possession"][0]==0)
                            override=None
                            if not ended and j<len(keys):
                                override=keys[j]
                            if ended:
                                if "team_pressure" in cur["sticky"]:override="B"
                                elif "pressure" in cur["sticky"]:override="C"
                            cur,hist,done=step(cur,hist,override or usual(cur,hist));assert not done
                            if recovered is None:
                                if cur["possession"][0]==0:recovered=j+1;recover_x=cur["ball"][0]
                                if cur["ball"][0]<-.65 and cur["possession"][0]==1:deep=True
                        outcomes[program]=dict(score=cur["score"],recovered=recovered,recovery_x=recover_x,box_entry=deep)
                    env.set_state(snapshot)
                    cases.append(dict(frame=i,score=s["score"],facts=facts,outcomes=outcomes));last=i
                previous=side
                s,h,done=step(s,h,usual(s,h));assert done==(i==3000)
            assert all(c["outcomes"]["base"]["score"]==series[c["frame"]+HORIZON] for c in cases)
        finally:env.close()
    save(path,dict(seed=seed,score=s["score"],cases=cases,policy=rank["policy"]))
    print(seed,len(cases),flush=True)


if __name__=="__main__":
    train=list(range(5351,5399));valid=list(range(5399,5431));OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(training=train,validation=valid,actions=list(PROGRAMS),duration=HORIZON,
       selection="New opponent outfield receipt within 24 ticks of our last touch, normal play, outside our defensive third. Nonoverlapping windows.",
       continuation="Use the same frozen tuned Inkling throughout. Only the pressure buttons in the first 12 to 30 native ticks vary."))
    order=[s for i,v in enumerate(valid) for s in (*train[i*len(train)//len(valid):(i+1)*len(train)//len(valid)],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(play,order))
