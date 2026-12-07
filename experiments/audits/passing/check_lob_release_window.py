"""Measure how robust the recorded lob was to its timing and directional follow-through."""
from functools import lru_cache
from math import dist
from pathlib import Path
import json
import sqlite3
import sys
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, CACHE
from compare_first_touch_exits import OUT as PARENT
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from passing_targets import held_key
from protect_lead_pass import decide
from render_ground_outlet_shape import PATH,SEED
from sampling_protocol import policy_id
from shot_preparation import metres

OUT=PARENT/"lob-release-window"
START=518


def engine():
    api=observer()
    from football_loop import state
    game=load_match(PATH);rows=game["decisions"];fs=game["features"]
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    checkpoint=(PATH.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=4096)
    def ask(system,text):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):return ask(*(m["content"] for m in messages))
    results=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(game,PATH)
        try:
            raw=env.reset()[0]
            for row in rows[:START]:raw=env.step(ids[row["action"]])[0][0]
            snap=env.get_state();initial=state(raw,12,fs);assert initial==rows[START]["state"]
            assert initial["possession"]==[0,6] and held_key(initial)=="1"
            for delay,aim in [(t,"6") for t in range(5)]+[(0,"1"),(0,"2"),(0,"3")]:
                env.set_state(snap);s=initial;history=rows[:START].copy();first=None;ended=False
                f=Path(tmp)/"trace";assert api.football_audit_open(bytes(f))==0
                for j in range(START,START+130):
                    age=j-START
                    history.append(dict(frame=j,state=s))
                    if s["active"]!=6 or s["possession"]!=[0,6] or s["mode"]!="normal":ended=True
                    if ended or age>delay+11:
                        key=decide(dict(game,decisions=history),j,choose)
                    elif age<delay:key="5"
                    elif age==delay+1:key=aim
                    else:key="h"
                    history[-1].update(action=keys[key],reply=key)
                    api.football_audit_step(j)
                    raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                    if not delay and aim=="6":assert s==rows[j+1]["state"] and key==rows[j]["reply"]
                    if first is None and s["mode"]!="normal":first=dict(tick=j+1,restart=s["mode"])
                    if first is None and s["possession"][0]>=0 and s["possession"]!=[0,6]:
                        team,shirt=s["possession"];p=metres(s["ours" if team==0 else "theirs"][shirt])
                        other="theirs" if team==0 else "ours"
                        gap=min(dist(p,metres(q)) for q,on in zip(s[other],s[other+"_active"]) if on)
                        first=dict(tick=j+1,team=team,shirt=shirt,gap=round(gap,1))
                    if s["score"]!=initial["score"]:break
                api.football_audit_open(None)
                lines=[line.split() for line in f.read_text().splitlines()]
                kicks={(t[2],t[3],t[4]):int(t[8]) for t in lines if t[0]=="P"}
                contact=next((dict(tick=int(t[1]),target=kicks.get((t[2],t[3],t[4]))) for t in lines
                             if t[0]=="T" and t[3:7]==["0","6","6","0"]),None)
                shots=[dict(tick=int(t[1]),team=int(t[3]),shirt=int(t[4])) for t in lines if t[0]=="T" and t[5:7]==["8","0"]]
                results.append(dict(delay=delay,heading=aim,first=first,kick=contact,shots=shots,score=s["score"]))
        finally:env.close();db.close();api.football_audit_open(None)
    save(OUT/"trial"/f"seed-{SEED}.json",dict(records=results))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Restore the same original box possession. Copy the actual pass, change only the delay by 0.1 to 0.4 seconds (idle retains movement), or change only the single steering input immediately after the lob. Stop prescribed inputs at release/loss or after the recorded eleven-tick follow-through. Resume the same hosted player through the next goal or 13 seconds. Validate the original branch at every native time step. These are timing and direction sensitivities of one situation, not independent matches."))
    db=DecisionCache(CACHE,"",(PATH.parent/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect([PATH],"trial",db,OUT,__file__)
    finally:db.db.close()
    assert len(rs)==8;print(json.dumps(rs),flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine()
    else:main()
