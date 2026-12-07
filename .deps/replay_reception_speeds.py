"""Estimate the return to three native touch speeds at the same advancing first reception."""
import fcntl
from functools import lru_cache
from math import dist, hypot
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from lead_contact_policy import decide
from match_store import load_match, save
from passing_targets import held_key
from play_crowded_warning import read
from play_reception_pace import OUT as PACE
from sampling_protocol import defense_sampler, policy_id
from short_pass_projection import UNIT, projected
from shot_preparation import metres

OUT = PACE/"three-native-touches"
HORIZON = 150


def facts(rows,i):
    s = rows[i]["state"]
    n = s["active"]
    if (not i or not n or s["possession"] != [0,n] or s["mode"] != "normal"
            or s["ball"][0] >= 0 or s["ball"][2] > .8 or "sprint" not in s["sticky"]
            or "dribble" in s["sticky"]):
        return
    prev = rows[i-1]["state"]
    if prev["mode"] != "normal" or prev["score"] != s["score"] or prev["possession"] == [0,n]:
        return
    head = held_key(s)
    if head not in ("3","6","9") or rows[i]["reply"] not in (head,"r","5"):
        return
    body = metres(s["ours"][n])
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on]
    gap, rival = min((dist(body, projected(s,"theirs",j,0)),j) for j in opponents)
    if gap > 5:
        return
    vec = UNIT[head]
    enemy = projected(s,"theirs",rival,0)
    alignment = sum((y-x)*v for x,y,v in zip(body,enemy,vec))/max(.01,gap)
    forward_room = min(dist((body[0]+t*vec[0]*.75, body[1]+t*vec[1]*.75), projected(s,"theirs",j,t))
                       for t in (3,5,8) for j in opponents)
    return dict(depth=round(body[0]+54.4,2), gap=round(gap,2), projection=round(alignment,3),
                lane=round(forward_room,2), speed=round(hypot(*metres(s["ours_direction"][n])),3),
                original=rows[i]["reply"], head=head, shirt=n)


def select(rows,seed):
    options=[]
    for i in range(1,len(rows)-HORIZON):
        if current:=facts(rows,i):
            options.append((i,current))
    Random(510493+seed).shuffle(options)
    picks={}
    for i,f in options:
        if all(abs(i-j)>=HORIZON for j in picks):
            picks[i]=f
            if len(picks)==4:break
    return sorted(picks.items())


def engine(path,group):
    from football_loop import state
    game=load_match(path)
    rows,fs,seed=game["decisions"],game["features"],game["seed"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        policy=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy,text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):
        return ask(messages[0]["content"],messages[1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];cursor=0
                for tick,geometry in select(rows,seed):
                    for row in rows[cursor:tick]:
                        raw=env.step(ids[row["action"]])[0][0]
                    cursor=tick
                    s0=rows[tick]["state"];n=s0["active"]
                    assert state(raw,12,fs)==s0
                    snapshot=env.get_state();outcomes={}
                    for arm,button in (("current",geometry["original"]),("ease","R"),("knock","d")):
                        env.set_state(snapshot);obs=raw
                        history=rows[:tick];live=dict(game,decisions=history);actions=[]
                        lost=progress=teammate=False;stopped=False;first_loss=None
                        gap1s=[];distance1s=[];sprint_ticks=double_ticks=0
                        for t in range(tick,tick+HORIZON):
                            s=state(obs,12,fs)
                            if arm=="current":
                                assert s==rows[t]["state"]
                                key=rows[t]["reply"]
                            else:
                                row=dict(frame=t,state=s);history.append(row)
                                key=decide(live,t,choose)
                                if t==tick:
                                    assert key==geometry["original"]
                                    key=button
                                row.update(reply=key,action=keys[key])
                            obs=env.step(ids[keys[key]])[0][0];actions.append(key)
                            q=state(obs,12,fs);dt=t-tick+1
                            if dt==1:
                                assert ("sprint" in q["sticky"])==(arm!="ease")
                                assert ("dribble" in q["sticky"])==(arm=="knock")
                            if dt<=10:
                                gap1s.append(dist(metres(q["ours"][n]),metres(q["ball"])))
                                distance1s.append(dist(metres(q["ours"][n]),metres(s0["ours"][n])))
                                double_ticks+=("sprint" in q["sticky"] and "dribble" in q["sticky"])
                                sprint_ticks+="sprint" in q["sticky"]
                            if not stopped and dt<=50:
                                if q["mode"]!="normal" or q["score"]!=s0["score"]:stopped=True
                                elif q["possession"][0]==1:
                                    lost=q["ball"][0]<0;first_loss=dt;stopped=True
                                elif q["possession"][0]==0:
                                    teammate|=q["possession"][1]!=n
                                    progress|=q["ball"][0]-s0["ball"][0]>=8/54.4
                        end=state(obs,12,fs)
                        if arm=="current":assert end==rows[tick+HORIZON]["state"]
                        else:
                            env.set_state(snapshot)
                            for key in actions:obs=env.step(ids[keys[key]])[0][0]
                            assert state(obs,12,fs)==end
                        gf,ga=[x-y for x,y in zip(end["score"],s0["score"])]
                        outcomes[arm]=dict(gf=gf,ga=ga,lost=lost,progress=progress,teammate=teammate,
                            first_loss=first_loss,gap1s=gap1s,travel1s=distance1s,sprint_ticks=sprint_ticks,
                            double_ticks=double_ticks,buttons="".join(actions),end_hash=state_hash(end))
                    env.set_state(snapshot)
                    records.append(dict(seed=seed,tick=tick,geometry=geometry,arms=outcomes))
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def run(replication_first=False):
    OUT.mkdir(parents=True,exist_ok=True)
    source=groups();splits={"train":source["screen"],"tune":source["first"],"held":source["second"],"replication":source["random"]}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in v] for k,v in splits.items()},
        design="Take up to four nonoverlapping outfield receptions per hard match, with an advancing direction already held, sprint on, dribble off, a challenger within five metres, and an ordinary decision to continue. Branch just the first action into keep sprint, release sprint, or add dribble while sprinting (native knock-on). All subsequent actions use the same reactive incumbent. Replay all three branches for fifteen seconds, checking native inputs, outcomes and end states. Fit a decision rule with goals scored minus goals conceded, a penalty for losing the ball at home, and a bonus for advancing eight metres before losing it. Separate training, tuning and two held-out fixture groups. Games for these trials are separate from the full-match pace comparison."))
    p=splits["train"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(name,{}).get("sampler"):
            system=cfg[name+"_system"];cache.specialists[system]=DecisionCache(CACHE,system,sampler)
    try:
        stages = ("replication","held") if replication_first else tuple(splits)
        for group in stages:
            paths=splits[group]
            records=collect(paths,group,cache,OUT,__file__)
            report={a:{metric:sum(r["arms"][a][metric] for r in records)
                       for metric in ("gf","ga","lost","progress","teammate","double_ticks","sprint_ticks")}
                    for a in ("current","ease","knock")}
            save(OUT/(group+".json"),dict(n=len(records),totals=report))
            print(group,len(records),report,flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():client.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        path,group=Path(sys.argv[2]),sys.argv[3]
        dest=OUT/group/path.name.replace("match-","seed-")
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not dest.is_file():engine(path,group)
    else:run("--replication-first" in sys.argv)
