"""Estimate when one scoreless first-touch decision helps using paired reactive native rollouts."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup
from lead_contact_policy import decide, menu
from lead_reception import read
from match_store import load_match, save
from play_first_touch_context import CONFIRM, GROUPS, OUT as PRIOR
from sampling_protocol import defense_sampler, policy_id
from test_contact_refresh import OUT as MAIN

OUT=MAIN/"scoreless-action-returns"
HORIZON=90
SPLITS=(("opponent_owner",.5),("depth",25),("rival_gap",1.2),("ball_gap",1.4),("race_margin",0.5))


def starts(game,config):
    choices=[];rows=game["decisions"]
    for i,row in enumerate(rows[:-HORIZON]):
        if sum(row["state"]["score"]):break
        answer=menu(rows,i,row["reply"],config)
        if answer:
            f=read(row["state"],include_scoreless=True)
            features=dict(opponent_owner=int(f["side"]==1),depth=f["depth"],rival_gap=f["pressure"],
                          ball_gap=f["gap"],race_margin=f["pressure"]-f["miss"])
            choices.append((i,answer,features))
    Random(92371+game["seed"]).shuffle(choices)
    selected=[]
    for c in choices:
        if all(abs(c[0]-s[0])>=HORIZON for s in selected):
            selected.append(c)
            if len(selected)==4:break
    return sorted(selected)


def outcomes(states,shirt):
    end=states[-1];secured=received=danger=own=streak=0
    for z in states[:30]:
        if sum(z["score"]) or z["mode"]!="normal":break
        side,n=z["possession"];own+=side==0
        received|=int(side==0 and n==shirt)
        streak=streak+1 if side==0 else 0
        secured|=int(streak>=5)
        danger|=int(side==1 and z["ball"][0]<-.68 and abs(z["ball"][1])<.24)
    return dict(gf=end["score"][0],ga=end["score"][1],secured=secured,received=received,danger=danger,own_ticks=own)


def engine(path,group):
    from football_loop import state
    g=load_match(path);fs=g["features"];rows=g["decisions"]
    config=json.loads((MAIN/"players/level_score/features.json").read_text())["lead_contact"]
    openings=starts(g,config);results=[]
    if openings:
        cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
        db=sqlite3.connect(CACHE.resolve().as_uri()+"?mode=ro",uri=True)
        @lru_cache(maxsize=8192)
        def ask(system,text):
            model=defense_sampler(fs,system,cp)
            hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                           (policy_id(model,system),text)).fetchone()
            if hit:return json.loads(hit[0])["key"]
            print(json.dumps([system,text]),flush=True)
            return json.loads(input())
        def sample(messages):return ask(messages[0]["content"],messages[-1]["content"])
        try:
            with simulator_slot():
                env,keys,ids=setup(g,path)
                try:
                    raw=env.reset()[0];cursor=0
                    for tick,(messages,tag),features in openings:
                        while cursor<tick:
                            raw=env.step(ids[rows[cursor]["action"]])[0][0];cursor+=1
                        active=rows[tick]["state"]["active"]
                        assert state(raw,g["view"],fs)==rows[tick]["state"]
                        original=rows[tick]["reply"];chosen=sample(messages)
                        assert chosen in tag["options"] and original==tag["original"]
                        # Stop both branches at their first goal so later restarts cannot affect the return.
                        actual_states=[]
                        for r in rows[tick+1:tick+HORIZON+1]:
                            actual_states.append(r["state"])
                            if sum(r["state"]["score"]):break
                        usual=outcomes(actual_states,active);new=usual
                        if chosen!=original:
                            snap=env.get_state();obs=raw;history=list(rows[:tick]);future=[]
                            for j in range(HORIZON):
                                snapshot=state(obs,g["view"],fs);entry=dict(state=snapshot,frame=tick+j);history.append(entry)
                                if j:
                                    k=decide(dict(g,decisions=history),tick+j,sample)
                                else:
                                    entry.update(rows[tick]);k=chosen
                                entry.update(reply=k,action=keys[k])
                                obs=env.step(ids[keys[k]])[0][0]
                                z=state(obs,g["view"],fs);future.append(z)
                                if sum(z["score"]):break
                            new=outcomes(future,active);env.set_state(snap)
                        results.append(dict(seed=g["seed"],tick=tick,usual_key=original,chosen=chosen,
                                            features=features,usual=usual,coached=new))
                finally:env.close()
        finally:db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=results))


def arm(rule,row):
    if rule["field"]=="always":return rule["left"]
    return rule["right"] if row["features"][rule["field"]]>=rule["cut"] else rule["left"]


def metrics(rows,rule):
    c=Counter()
    for r in rows:
        a=arm(rule,r)
        c.update(r[a]);c.update(cases=1,offered=int(a=="coached"),changed=int(a=="coached" and r["chosen"]!=r["usual_key"]))
    return c


def utility(c):
    return c["gf"]-1.5*c["ga"]+.18*c["secured"]-.15*c["danger"]+.001*c["own_ticks"]


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={"development":GROUPS,"held":CONFIRM},splits=[list(s) for s in SPLITS],
        method="From the last 80 verified hard games, sample up to four nonoverlapping 0-0 windows per fixture without using outcomes. From exactly the same state, intervene on only one direction, sampled from the frozen scoreless-coaching prompt. The current player reacts normally for nine seconds or to the first goal; verify the recorded baseline start. Fit a one-split gate on the first 40 fixtures using goals for minus 1.5 times conceded, plus 0.18 for five ticks of own possession in three seconds, minus 0.15 for a deep central opponent possession, plus 0.001 per own tick in three seconds. Each side of a split needs at least twelve cases. Select a split only if it beats both constant strategies in training. On the other 40 require more utility than both constant strategies, no additional concessions and at least as many secured possessions as the current player."))
    paths={k:[PRIOR/d/"coached"/f"match-{s}.json" for d,seeds in gs.items() for s in seeds]
           for k,gs in (("development",GROUPS),("held",CONFIRM))}
    base=PRIOR/"players/coached";cfg=json.loads((base/"features.json").read_text())["passing_target_comparison"]
    cache=DecisionCache(CACHE,"",(base/"sampler-checkpoint.txt").read_text().strip())
    for feature in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(feature,{}).get("sampler"):
            system=cfg[feature+"_system"];cache.specialists[system]=DecisionCache(cache.path,system,sampler)
    constant={a:dict(field="always",left=a) for a in ("usual","coached")}
    rule=None;reports={}
    try:
        for group,ps in paths.items():
            rows=collect(ps,group,cache,OUT,__file__)
            if group=="development":
                best=max(utility(metrics(rows,r)) for r in constant.values())
                for field,cut in SPLITS:
                    n=sum(r["features"][field]>=cut for r in rows)
                    if min(n,len(rows)-n)<12:continue
                    for left,right in (("usual","coached"),("coached","usual")):
                        probe=dict(field=field,cut=cut,left=left,right=right)
                        val=utility(metrics(rows,probe))
                        if val>best+1e-8:rule,best=probe,val
                frozen_json(OUT/"frozen-rule.json",dict(rule=rule))
            policies=dict(constant)
            if rule:policies["gate"]=rule
            reports[group]={k:metrics(rows,v) for k,v in policies.items()}
            print(group,len(rows),json.dumps(reports[group]),flush=True)
    finally:
        for extra in cache.specialists.values():extra.db.close()
        cache.db.close()
    a=reports["held"]
    qualified=bool(rule and utility(a["gate"])>max(utility(a[k]) for k in constant) and
                   a["gate"]["ga"]<=min(a[k]["ga"] for k in constant) and a["gate"]["secured"]>=a["usual"]["secured"])
    save(OUT/"report.json",dict(rule=rule,groups=reports,eligible=qualified))
    print("qualified",qualified,rule,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
