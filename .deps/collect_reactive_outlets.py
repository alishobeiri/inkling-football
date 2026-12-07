"""Random first-touch forks with an independently reacting football player on each branch."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sqlite3
import sys

from audit_first_hard_concessions import folders
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from passing_target_comparison import decide
from receipt_field_value import features as field_features
from receipt_outlet import read
from sampling_protocol import policy_id
from test_receipt_outlet_matches import STUDY

OUT=STUDY/"forks"
HORIZON=150
SAMPLES={"earlier":6,"recent":4}


def sample(rows,seed,group):
    candidates=[]
    for i,r in enumerate(rows[:-HORIZON]):
        if r["state"]["score"][1]:break
        if r.get("target_comparison"):continue
        if read(rows,i,r["reply"]):
            candidates.append(i)
    Random(74993+seed).shuffle(candidates)
    selected=[]
    for i in candidates:
        if all(abs(t-i)>=30 for t in selected):selected.append(i)
        if len(selected)>=SAMPLES[group]:break
    return sorted(selected)


def observe(states,start):
    initial=start["score"];s=states[-1];gf,ga=(v-u for v,u in zip(s["score"],initial))
    home_loss=outlet=progress=False
    for z in states[:30]:
        if z["mode"]!="normal" or z["score"]!=initial:break
        side,n=z["possession"]
        if side==1:
            home_loss=z["ball"][0]<0
            break
        if side==0:
            outlet|=n!=start["active"]
            progress|=z["ball"][0]>start["ball"][0]+.147
    targets={}
    for end in (50,100,HORIZON):
        z=states[min(len(states),end)-1]
        goals=[v-u for v,u in zip(z["score"],initial)]
        targets[str(end)]=dict(goals=goals,features=field_features(z) if goals==[0,0] else None)
    return dict(gf=gf,ga=ga,own_half_loss=home_loss,outlet=outlet,progress=progress,targets=targets,
                end_hash=state_hash(s),ticks=len(states))


def engine(path,group):
    from football_loop import state
    game=load_match(path);rs=game["decisions"];fs=game["features"];seed=game["seed"]
    opens=sample(rs,seed,group)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];j=0
                for t in opens:
                    while j<t:
                        raw=env.step(ids[rs[j]["action"]])[0][0];j+=1
                    start=state(raw,game["view"],fs);assert start==rs[t]["state"]
                    snap=env.get_state();usual=rs[t]["reply"];facts=read(rs,t,usual)
                    arms={}
                    for name,button in (("usual",usual),("pass","p")):
                        env.set_state(snap);hist=list(rs[:t]);obs=raw;states=[];buttons=[]
                        for at in range(t,t+HORIZON):
                            row=dict(frame=at,state=state(obs,game["view"],fs));hist.append(row)
                            if name=="usual":
                                assert row["state"]==rs[at]["state"]
                                key=rs[at]["reply"]
                            else:
                                key=decide(dict(game,decisions=hist),at,choose)
                                if at==t:
                                    assert key==usual
                                    key=button
                            row.update(reply=key,action=keys[key]);buttons.append(key)
                            obs=env.step(ids[keys[key]])[0][0]
                            z=state(obs,game["view"],fs);states.append(z)
                            if z["score"]!=start["score"]:break
                        if name=="usual":assert states[-1]==rs[at+1]["state"]
                        arms[name]=dict(**observe(states,start),buttons="".join(buttons))
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=t,usual=usual,x=facts["x"],state_hash=state_hash(start),arms=arms))
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def main(group):
    OUT.mkdir(exist_ok=True,parents=True)
    ps=[p for folder in folders()[group] for p in sorted(folder.glob("match-*.json"))]
    frozen_json(OUT/(group+"-design.json"),dict(matches=list(map(str,ps)),samples_per_seed=SAMPLES[group],
        horizon=HORIZON,method="Sample distinct first own-half receptions before the first concession without conditioning on "
        "what follows. Restore the game and replace only the first movement button with a short pass. From the next tick "
        "let the same Inkling player react to the changed state. End each branch at fifteen seconds or the first goal. "
        "Verify all baseline states; retain both action sequences, snapshots, goals and the field-value inputs."))
    cp=(ps[0].parent/"sampler-checkpoint.txt").read_text().strip()
    assert all((p.parent/"sampler-checkpoint.txt").read_text().strip()==cp for p in ps)
    cache=DecisionCache(CACHE,"",cp)
    try:rs=collect(ps,group,cache,OUT,__file__)
    finally:cache.db.close()
    print(group,len(rs),"paired opportunities",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:main(sys.argv[1])
