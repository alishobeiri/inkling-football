"""Follow one isolated recovery decision per hard fixture all the way to the final whistle."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from coach_defensive_examples import OUT as COACH
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from forecast_remaining_hard_goals import OUT as CRITIC,projected_end,snapshot
from lead_contact_policy import decide
from learn_hard_defensive_examples import OUT as STUDY
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from sampling_protocol import policy_id,defense_sampler

OUT=STUDY/"isolated-full-time-returns"


def engine(path,stage):
    from football_loop import state
    name=path.name.replace("match-","seed-")
    options=read(STUDY/stage/name)["records"]
    if not options:
        save(OUT/stage/name,dict(records=[]));return
    seed=int(path.stem[6:])
    event=Random(seed+913701).choice(options)
    t=event["tick"]
    if event["chosen"]==event["tag"]["alternative"]:
        selected=event
    else:
        selected=next(r for r in read(COACH/stage/name)["records"] if r["tick"]==t)
    assert selected["tag"]==event["tag"]
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def ask(system,text):
        identity=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(identity,text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(v):return ask(v[0]["content"],v[1]["content"])
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                obs=env.reset()[0]
                for row in rows[:t]:obs=env.step(ids[row["action"]])[0][0]
                assert state(obs,12,fs)==rows[t]["state"]
                start=env.get_state();history=rows[:t];live=dict(g,decisions=history)
                short=selected["arms"]["read"];actions=[];checks={}
                for i in range(t,len(rows)):
                    s=state(obs,12,fs)
                    if i==t+200:
                        assert state_hash(s)==short["end_hash"]
                        after=dict(current=snapshot(rows[i]["state"]),alternative=snapshot(s))
                    if (i-t)%150==0:checks[i]=state_hash(s)
                    row=dict(frame=i,state=s);history.append(row)
                    planned=decide(live,i,choose)
                    if i==t:assert planned==event["tag"]["original"]
                    key=short["buttons"][i-t] if i<t+200 else planned
                    row.update(reply=key,action=keys[key]);actions.append(key)
                    batch,_,done,_=env.step(ids[keys[key]]);obs=batch[0];assert done==(i==3000)
                final=state(obs,12,fs)
                env.set_state(start);obs=env.unwrapped.observation()[0]
                for i,k in enumerate(actions,t):
                    if i in checks:assert state_hash(state(obs,12,fs))==checks[i]
                    batch,_,done,_=env.step(ids[keys[k]]);obs=batch[0];assert done==(i==3000)
                assert state(obs,12,fs)==final
                env.set_state(start);obs=env.unwrapped.observation()[0]
                for r in rows[t:]:
                    batch,_,done,_=env.step(ids[r["action"]]);obs=batch[0]
                assert done and state(obs,12,fs)==g["final_state"]
            finally:env.close()
    finally:db.close()
    save(OUT/stage/name,dict(records=[dict(seed=seed,tick=t,tag=event["tag"],factual=event["chosen"],
        current=g["score"],alternative=final["score"],short={k:{v:a[v] for v in ("gf","ga","regained","box")}
            for k,a in selected["arms"].items()},after_20s=after,at_start=rows[t]["state"]["score"],
        verified=len(actions),buttons="".join(actions))]))


def main():
    import numpy as np
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Uniformly pick one of the previously replayed openings per fixture with a fixed seed, independently of outcome. Compare the two native 20-second reactive branches. After that period the same original Inkling plays both to the final whistle. Verify the original and alternative against final native states and intermediate hashes. Report full-time clean wins, scored and conceded and compare 20-second goal difference and a previously trained full-time critic to the final paired goal difference. Reuse the already frozen initial Inkling choices to score the factual, coached and action-value contexts. These are isolated interventions, distinct from whole-match policy tests."))
    fixtures=groups();p=fixtures["screen"][0].parent
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    config=read(p/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if model:=config.get(k,{}).get("sampler"):
            s=config[k+"_system"];cache.specialists[s]=DecisionCache(CACHE,s,model)
    try:
        reports={}
        for stage in ("screen","second"):
            cs=collect(fixtures[stage],stage,cache,OUT,__file__)
            assert len({r["seed"] for r in cs})==len(cs)
            coach={(r["seed"],r["tick"]):r["coached"] for r in read(COACH/(stage+"-outcomes.json"))}
            value={(r["seed"],r["tick"]):r["key"] for r in read(STUDY/"paired-action-values"/(stage+"-choices.json"))}
            scores={k:[] for k in ("current","factual","coached","action_values","always_example")}
            observed=[];short=[];predicted=[]
            head=read(CRITIC/"model.json")["field"]
            for r in cs:
                ix=(r["seed"],r["tick"]);o=r["tag"]["original"]
                for k,button in (("current",o),("factual",r["factual"]),("coached",coach[ix]),
                                 ("action_values",value[ix]),("always_example",r["tag"]["alternative"])):
                    scores[k].append(r["current"] if button==o else r["alternative"])
                delta=lambda v:v[0]-v[1]
                observed.append(delta(r["alternative"])-delta(r["current"]))
                a,b=r["short"]["current"],r["short"]["read"]
                short.append(b["gf"]-b["ga"]-a["gf"]+a["ga"])
                q=r["after_20s"]
                predicted.append(delta(projected_end(q["alternative"],head))-delta(projected_end(q["current"],head)))
            def quality(v):
                v=np.asarray(v);y=np.asarray(observed);mask=(np.abs(v)>1e-6)&(y!=0)
                return dict(nonzero_both=int(mask.sum()),correct=int((v[mask]*y[mask]>0).sum()),
                            paired_error=float(np.square(v-y).mean()))
            reports[stage]=dict(n=len(cs),totals={k:score_totals(v) for k,v in scores.items()},
                twenty_seconds=quality(short),critic=quality(predicted),verified_ticks=sum(r["verified"] for r in cs))
            save(OUT/(stage+".json"),reports[stage]);print(stage,reports[stage],flush=True)
        save(OUT/"results.json",reports)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
