"""Test a named sideways outlet with Inkling deciding separately whether to aim and then pass."""
from collections import Counter
from functools import lru_cache
import json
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
from passing_targets import held_key
from qualify_hard_receipt_policy import OUT as QUAL
from sampling_protocol import policy_id
from outlet_pass_intent import SYSTEM, SECOND, REMEMBER, opening, release_target, release_text, reminder_text


OUT=QUAL.parent/"two-touch-receivers"
def choice(rows,t):
    return opening(rows,t,rows[t]["reply"])


def engine(path,stage):
    from football_loop import state
    g=load_match(path);rows=g["decisions"];fs=g["features"];seed=g["seed"]
    possibilities=[]
    for t,r in enumerate(rows[:-HORIZON]):
        if r["state"]["score"][1]:break
        alternate=choice(rows,t)
        if alternate:possibilities.append((t,alternate))
    random=Random(51029+seed);random.shuffle(possibilities);starts=[]
    for t,offer in possibilities:
        if all(abs(t-j)>40 for j,_ in starts):starts.append((t,offer))
        if len(starts)>=3:break
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip();db=sqlite3.connect(CACHE.resolve().as_uri()+"?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,prompt):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([system,prompt]),flush=True)
        return json.loads(input())
    def play_normal(pair):return ask(pair[0]["content"],pair[1]["content"])
    cases=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];j=0
                for t,offer in sorted(starts):
                    while j<t:raw=env.step(ids[rows[j]["action"]])[0][0];j+=1
                    start=state(raw,g["view"],fs);assert start==rows[t]["state"]
                    snap=env.get_state()
                    arms={};trace={}
                    modes=("remembered",) if stage=="remembered" else ("usual","aim_only","two_touch")
                    for mode in modes:
                        env.set_state(snap);hist=list(rows[:t]);obs=raw;states=[];buttons=[];changed=False;aimed=False;pending=False
                        for i in range(t,t+HORIZON):
                            s=state(obs,g["view"],fs)
                            row=dict(frame=i,state=s);hist.append(row)
                            if not changed:
                                assert s==rows[i]["state"]
                                row.update(rows[i]);key=row["reply"]
                            else:key=decide(dict(g,decisions=hist),i,play_normal)
                            usual=key
                            if i==t and mode!="usual":
                                key=offer["aim"] if mode=="aim_only" else ask(SYSTEM,offer["prompt"])
                                assert key in (usual,offer["aim"]);aimed=key==offer["aim"]
                            if mode in ("two_touch","remembered") and i==t+1 and aimed and s["mode"]=="normal" and s["possession"]==start["possession"] and s["active"]==start["active"] and held_key(s)==offer["aim"]:
                                target=release_target(s,start,offer["aim"],offer["receiver"])
                                if target:
                                    trace["second_offered"]=True
                                    if usual!="p":
                                        message=release_text(s,target,usual)
                                        key=ask(SECOND,message);assert key in ("p",usual)
                                    trace["short_chosen"]=key=="p"
                                    pending=key=="p"
                            if mode=="remembered" and pending and i>=t+2:
                                pending=(i<=t+8 and s["mode"]=="normal" and s["possession"]==start["possession"] and s["active"]==start["active"])
                                if pending and key!=offer["aim"]:
                                    heading=offer["aim"]
                                    text=reminder_text(s,offer["receiver"],heading,i-t-1,usual)
                                    key=ask(REMEMBER,text);assert key in (heading,usual)
                                    trace["reminders"]=trace.get("reminders",0)+1
                                    trace["kept"]=trace.get("kept",0)+int(key==heading)
                                    pending=key==heading
                            if key!=usual:changed=True;row.pop("target_comparison",None)
                            row.update(action=keys[key],reply=key);buttons.append(key)
                            obs=env.step(ids[keys[key]])[0][0];z=state(obs,g["view"],fs);states.append(z)
                            if z["score"]!=start["score"]:break
                        if not changed:assert states[-1]==rows[i+1]["state"]
                        if mode in ("two_touch","remembered"):trace["aimed"]=aimed
                        arms[mode]=dict(**observe(states,start),buttons="".join(buttons))
                    cases.append(dict(seed=seed,tick=t,offer=offer,trace=trace,arms=arms))
                    env.set_state(snap)
            finally:env.close()
    finally:db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=cases))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,second_system=SECOND,method="Evaluate the incumbent on at most "
        "three separated first controlled touches per seed from forty completed hard fixtures. Select before looking "
        "at outcomes: current ground lane at most 1.5 m clear and another onside outfielder with 1.5 m more lane "
        "clearance and 3.2 m receiving room within 28 m. Compare original, forced re-aim only, and a hosted two-stage "
        "choice. The next action is always reconsidered. All subsequent decisions react to the changed state until "
        "the next goal or 15 simulated seconds. For a full-match test require fewer conceded, better goal margin, "
        "fewer own-half losses, at least four more successful teammate outlets, and no more conceded in the second "
        "set of twenty seeds. These are new rollout opportunities from the qualification."))
    paths=[p for group in ("first","second") for p in sorted((QUAL/group/"usual").glob("match-*.json"))]
    assert len(paths)==40
    cp=(paths[0].parent/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    try:rows=collect(paths,"forks",cache,OUT,__file__)
    finally:cache.db.close()
    results={}
    for group,rs in (("all",rows),("first",[r for r in rows if r["seed"]<18965]),("second",[r for r in rows if r["seed"]>=18965])):
        stats={m:Counter() for m in ("usual","aim_only","two_touch")};usage=Counter()
        for r in rs:
            usage.update(r["trace"])
            for m,c in r["arms"].items():stats[m].update(n=1,gf=c["gf"],ga=c["ga"],own_half_loss=c["own_half_loss"],outlet=c["outlet"],progress=c["progress"])
        results[group]=dict(stats=stats,usage=usage)
    a=results["all"]["stats"]["usual"];b=results["all"]["stats"]["two_touch"];s=results["second"]["stats"]
    passed=b["ga"]<a["ga"] and b["gf"]-b["ga"]>a["gf"]-a["ga"] and b["own_half_loss"]<a["own_half_loss"] and b["outlet"]>=a["outlet"]+4 and s["two_touch"]["ga"]<=s["usual"]["ga"]
    save(OUT/"results.json",dict(passed=passed,groups=results))
    print(passed,results,flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
