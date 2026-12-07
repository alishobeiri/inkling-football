"""Try a one-button intervention from the same native state and let the player react afterward."""
from collections import Counter
from functools import lru_cache
import json
from math import dist
from pathlib import Path
from random import Random
import sqlite3
import sys

from branch_return_run import collect
from collect_reactive_outlets import HORIZON, observe
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from passing_target_comparison import decide
from protected_pass import turn
from sampling_protocol import policy_id
from shot_preparation import metres
from test_receipt_outlet_matches import STUDY


OUT=STUDY/"long-release"
MODES=("usual","short","turn","break_repetition")


def intervention(mode,rows,i,t,n):
    s=rows[i]["state"]
    if i==t and mode=="short":return "p"
    if i==t and mode=="turn":return turn(s)
    if mode!="break_repetition" or i<t+4 or s["possession"]!=[0,n] or s["active"]!=n:
        return
    recent=rows[i-4:i]
    if rows[i]["reply"]==recent[0]["reply"] and all(r["reply"]==recent[0]["reply"] and r["reply"] in ("h","l") and
           r["state"]["possession"]==[0,n] for r in recent):
        if dist(metres(s["ball"]),metres(recent[0]["state"]["ball"]))<1.2:
            return turn(s)


def engine(path,group):
    from football_loop import state
    game=load_match(path);rows=game["decisions"];seed=game["seed"];features=game["features"]
    starts=[r for r in json.loads((OUT/"probe-design.json").read_text())["cases"] if r["seed"]==seed]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(CACHE.resolve().as_uri()+"?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def lookup(system,prompt):
        cached=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        if cached:return json.loads(cached[0])["key"]
        print(json.dumps([system,prompt]),flush=True)
        return json.loads(input())
    def ask(messages):return lookup(messages[0]["content"],messages[1]["content"])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];j=0
                for case in sorted(starts,key=lambda r:r["tick"]):
                    t=case["tick"]
                    while j<t:
                        raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                    start=state(raw,game["view"],features);assert start==rows[t]["state"]
                    snap=env.get_state();arms={}
                    for mode in MODES:
                        env.set_state(snap);obs=raw;hist=list(rows[:t]);states=[];buttons=[];changed_at=None;original_spell=True
                        for i in range(t,min(t+HORIZON,len(rows))):
                            current=state(obs,game["view"],features)
                            row=dict(frame=i,state=current);hist.append(row)
                            if changed_at is None:
                                assert current==rows[i]["state"]
                                row.update(rows[i]);key=row["reply"]
                                side,owner=current["possession"]
                                original_spell = original_spell and current["mode"]=="normal" and (side<0 or side==0 and owner==start["active"])
                                if i==t or mode=="break_repetition" and original_spell:
                                    alt=intervention(mode,hist,i,t,start["active"])
                                    if alt and alt!=key:
                                        changed_at=i;key=alt;row.pop("target_comparison",None)
                            else:
                                key=decide(dict(game,decisions=hist),i,ask)
                            row.update(reply=key,action=keys[key]);buttons.append(key)
                            obs=env.step(ids[keys[key]])[0][0]
                            z=state(obs,game["view"],features);states.append(z)
                            if z["score"]!=start["score"]:break
                        if changed_at is None:
                            assert states[-1]==(rows[i+1]["state"] if i+1<len(rows) else game["final_state"])
                        arms[mode]=dict(**observe(states,start),changed_at=changed_at,buttons="".join(buttons))
                    records.append(dict(seed=seed,tick=t,diagnostic=case["conceded"],representative=case["representative"],arms=arms))
                    env.set_state(snap)
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=records))


def main():
    cases=json.loads((OUT/"result.json").read_text())["cases"]
    sampled=set()
    for lower in (18845,18865):
        pop=[(r["seed"],r["tick"]) for r in cases if lower<=r["seed"]<lower+20]
        sampled.update(Random(39301+lower).sample(pop,min(50,len(pop))))
    selected=[dict(r,representative=(r["seed"],r["tick"]) in sampled) for r in cases
              if r["conceded"] or (r["seed"],r["tick"]) in sampled]
    frozen_json(OUT/"probe-design.json",dict(method="Compare the original action, an immediate short pass, a turn into "
        "the largest open channel, and giving a new heading once four high/long presses leave the ball nearly stationary. "
        "Perturb at most one button per fork and let the same Inkling policy react until fifteen seconds or the first goal. "
        "Measure the nine known concessions separately from two random samples of fifty opportunities, chosen without "
        "their outcomes. Before considering live use, require better goal difference, no extra concessions and fewer "
        "own-half losses on the random sample. Inspect both groups separately.",cases=selected))
    files=[p for g in ("development","confirmation") for p in sorted((STUDY/g/"learned").glob("match-*.json"))
           if any(r["seed"]==int(p.stem[6:]) for r in selected)]
    cp=(files[0].parent/"sampler-checkpoint.txt").read_text().strip();cache=DecisionCache(CACHE,"",cp)
    try:rows=collect(files,"probes",cache,OUT,__file__)
    finally:cache.db.close()
    samples={"known_concessions":[r for r in rows if r["diagnostic"]],
             "random":[r for r in rows if r["representative"]]}
    samples.update({k:[r for r in samples["random"] if (r["seed"]<18865)==early] for k,early in (("first",True),("second",False))})
    results={}
    for name,sample in samples.items():
        stats={m:Counter() for m in MODES}
        for r in sample:
            for m,a in r["arms"].items():
                stats[m].update(n=1,changed=a["changed_at"] is not None,gf=a["gf"],ga=a["ga"],own_half_loss=a["own_half_loss"],outlet=a["outlet"],progress=a["progress"])
        results[name]=stats
    save(OUT/"probe-results.json",results)
    print(results,flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
