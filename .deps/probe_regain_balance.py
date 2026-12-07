"""Compare counterfactual first touches on short-lived recoveries. All subsequent choices come from Inkling."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from branch_return_run import collect
from compare_dribble_pursuit import ROOT,CACHE
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,keys_for,options
from protect_lead_pass import decide
from regain_balance import recovery
from sampling_protocol import policy_id

OUT=PARENT/"contested-regain-decisions"
ARMS=("usual","short","clear","settle","brake","momentum","space")
SPAN=130

def opens(g,group):
    rows=g["decisions"]
    if group=="goals":
        audit=json.loads((PARENT/"official-medium-review.json").read_text())
        out={}
        for m in audit["matches"]:
            for e in m["concessions"]:
                if e["seed"]!=g["seed"] or e["origin"]["kind"]!="own_half_turnover":continue
                end=e["origin"]["tick"]
                i=next(i for i in range(end,max(-1,end-40),-1) if recovery(rows,i))
                out[i]=e["tick"]
        return out
    candidates=[i for i in range(len(rows)-SPAN) if recovery(rows,i)]
    ranked=sorted(candidates,key=lambda i:sha256(f"contested-recovery-v1 {g['seed']} {i}".encode()).digest())
    chosen=[]
    for i in ranked:
        if all(abs(i-j)>=SPAN for j in chosen):chosen.append(i)
        if len(chosen)==6:break
    return dict.fromkeys(sorted(chosen))

def button(arm,k,f):
    mapping=dict(short="p",clear="s",settle="x",brake="R",momentum=f["momentum"],space=f["space"])
    return mapping.get(arm) or k

def engine(path,group):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    points=opens(g,group);records=[]
    dest=OUT/group/path.name.replace("match-","seed-")
    if not points:
        save(dest,dict(records=[]));return
    names,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def sample(pair):return ask(pair[0]["content"],pair[1]["content"])
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
              other_config_options=dict(action_set=names,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows[:max(points)+1]):
                if i in points:
                    initial=row["state"];f=recovery(rows,i);assert state(raw,12,fs)==initial
                    snap=env.get_state();by_key={};outcomes={}
                    for arm in ARMS:
                        k0=row["reply"] if arm=="usual" else button(arm,row["reply"],f)
                        if k0 in by_key:
                            outcomes[arm]=by_key[k0];continue
                        env.set_state(snap);s=initial;hist=rows[:i].copy();phase=True
                        retained=0;first_loss=None;exit_upfield=False;held_two=False;teammate=False;lost_to=None
                        for j in range(i,min(i+SPAN,len(rows))):
                            if arm=="usual":k=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s))
                                k=k0 if j==i else decide(dict(g,decisions=hist),j,sample)
                                hist[-1].update(reply=k,action=keys[k])
                            s=state(env.step(ids[keys[k]])[0][0],12,fs);age=j+1-i
                            if arm=="usual":assert s==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            if s["score"]!=initial["score"]:break
                            side,n=s["possession"]
                            if phase and (side==1 or s["mode"]!="normal"):
                                phase=False;first_loss=age;lost_to="opponent" if side==1 and s["mode"]=="normal" else s["mode"]
                            if phase and side==0:
                                retained+=1
                                held_two|=age>=20
                                teammate|=n!=initial["active"]
                                exit_upfield|=(s["ball"][0]-initial["ball"][0])*54.4>=12
                        result=dict(button=k0,gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                            retained=retained,kept_two=held_two,completed=teammate,advanced=exit_upfield,
                            first_loss_ticks=first_loss,lost_to=lost_to,end=j+1)
                        outcomes[arm]=by_key[k0]=result
                    if group=="goals":
                        assert outcomes["usual"]["ga"]==1 and outcomes["usual"]["end"]==points[i]
                    records.append(dict(seed=seed,tick=i,situation=f,score=initial["score"],outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
        finally:env.close();db.close()
    save(dest,dict(records=records))

def totals(records):
    report={}
    for a in ARMS:
        counts=Counter()
        for r in records:
            o=r["outcomes"][a];counts.update({k:o[k] for k in ("ga","gf","retained","kept_two","advanced","completed")})
            counts["changed"]+=o["button"]!=r["outcomes"]["usual"]["button"]
        report[a]=counts
    return report

def main(group):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    if group=="goals":source=ROOT/json.loads((PARENT/"official-medium.json").read_text())["folder"]
    else:source=PARENT/group/"medium/score"
    files=sorted(source.glob("match-*.json"));assert len(files)==20
    cache=DecisionCache(CACHE,"",(source/"sampler-checkpoint.txt").read_text().strip())
    try:rs=collect(files,group,cache,OUT,__file__)
    finally:cache.db.close()
    if group=="goals":assert len(rs)==6
    numbers=totals(rs)
    save(OUT/(group+".json"),dict(fixtures=len(files),positions=len(rs),summary=numbers))
    print(group,len(rs),numbers,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:main(sys.argv[1])
