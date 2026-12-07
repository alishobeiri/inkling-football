"""Replay the last lofted-pass decision before each matching concession in the new medium qualification."""
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_availability import INDEX
from audit_attack_origins import origins
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from pass_length import describe,options
from player_context import messages_at
from test_recent_play import config

FOLDER=ROOT/"runs/staged-reliability/medium/20261202T074339299070Z"


def locate(g,phase):
    rows=g["decisions"];last=phase["tick"]-1
    while last>=0 and rows[last]["state"]["possession"][0]!=0:last-=1
    for t in range(last,max(-1,last-31),-1):
        r=rows[t];s=r["state"]
        if s["mode"]!="normal" or s["possession"][0]==1:break
        if r["reply"]=="h" and s["possession"]==[0,s["active"]]:return t
    raise ValueError("Lofted input was missing from a classified turnover")


def branch(g,events):
    rr=g["decisions"];seed=g["seed"];game,answers=config("recent","defense-full");fs=game["features"]
    out=[]
    with simulator_slot(interactive=True):
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for t,r in enumerate(rr[:max(events)+1]):
                if t in events:
                    s=r["state"];assert state(raw,12,fs)==s
                    snap=env.get_state();original=r["reply"];f=options(rr,t,original);outs={};end=min(3000,t+150)
                    for k in (original,"p"):
                        env.set_state(snap);obs=s;h=rr[max(0,t-7):t];poss=None
                        for j in range(t,end):
                            game["decisions"]=h+[dict(state=obs,frame=j)];a,b=messages_at(game,len(h))
                            ordinary=answers[a["content"]][b["content"]]
                            move=k if j==t else ordinary
                            if k==original:assert obs==rr[j]["state"] and move==rr[j]["reply"]
                            h=(h+[dict(state=obs,reply=move,frame=j)])[-7:]
                            batch,_,done,_=env.step(INDEX[move]);obs=state(batch[0],12,fs)
                            if poss is None:
                                side,n=obs["possession"]
                                if obs["mode"]!="normal" or obs["score"]!=s["score"]:poss=["restart",j+1-t]
                                elif side==1 or side==0 and n!=s["active"]:poss=[side,n,j+1-t]
                        if k==original:assert obs==rr[end]["state"]
                        outs[k]=dict(score=obs["score"],next_other_owner=poss)
                    env.set_state(snap)
                    out.append(dict(seed=seed,tick=t,goal_tick=events[t],shirt=s["active"],score=s["score"],original=original,
                        in_passing_experiment=f is not None,comparison=describe(f) if f else None,outcomes=outs))
                new,_,_,_=env.step(INDEX[r["reply"]]);raw=new[0]
        finally:env.close()
    return out


def main():
    result=[]
    for p in sorted(FOLDER.glob("match-*.json")):
        g=load_match(p);phases,_=origins(g)
        events={locate(g,f):f["goal_tick"] for f in phases if f["goals"] and f["origin"]=="after our high pass"}
        if "--early" in sys.argv:
            rr=g["decisions"]
            events={j:end for t,end in events.items() for j in (t-2,t-4,t-6,t-9) if j>=0
                and rr[j]["state"]["mode"]=="normal" and rr[j]["state"]["possession"]==[0,rr[t]["state"]["active"]]
                and rr[j]["state"]["active"]==rr[t]["state"]["active"] and rr[j]["reply"]!="p"}
        if events:result.extend(branch(g,events))
    name="early-outlet-replays.json" if "--early" in sys.argv else "lofted-turnover-replays.json"
    save(FOLDER/name,dict(method="Retrospective explanation of conceded goals only. One alternative button from the identical state, then the same frozen hosted player in both branches. Compare scores over the next 150 ticks. These matches do not train the passing candidate.",cases=result))
    print([(v["seed"],v["tick"],v["outcomes"]) for v in result],flush=True)


if __name__=="__main__":main()
