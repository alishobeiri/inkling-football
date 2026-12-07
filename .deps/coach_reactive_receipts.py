"""Branch at the first controlled touch before goals and comparable safe receptions, then let Inkling react."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from audit_first_hard_concessions import OUT,folders
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from hard_first_touch import situation
from match_store import load_match,save
from passing_target_comparison import decide
from sampling_protocol import policy_id

DEST=OUT/"reactive-receipts"
HORIZON=100


def candidates(group):
    known=json.loads((OUT/f"{group}-known-first-touch.json").read_text())["cases"]
    paths={int(p.stem[6:]):p for d in folders()[group] for p in d.glob("match-*.json")}
    jobs=[]
    for e in known:
        r=next((r for r in e["windows"] if r["phase"]=="receipt" and 0<e["goal"]-r["t"]<=HORIZON),None)
        if not r:continue
        p=paths[e["seed"]];g=load_match(p);rs=g["decisions"];t=r["t"];x=r["x"];controls=[]
        if t+HORIZON>=len(rs):continue
        for j,row in enumerate(rs[:-HORIZON]):
            if j>=e["goal"]:break
            if abs(j-t)<=HORIZON or row.get("target_comparison") or rs[j+HORIZON]["state"]["score"][1]:continue
            f=situation(rs,j,row["reply"])
            if not f or f["phase"]!="receipt":continue
            z=f["x"]
            distance=sum(((x[k]-z[k])/s)**2 for k,s in ((0,10),(1,8),(2,1.5),(4,1),(5,.3),(9,2)))
            controls.append((distance,j))
        if controls:
            jobs.append(dict(seed=e["seed"],path=str(p),case=t,control=min(controls)[1]))
    return jobs


def run_engine(path,group):
    from football_loop import state
    jobs=json.loads((DEST/"design.json").read_text())["groups"][group]
    game=load_match(path);rs=game["decisions"];fs=game["features"];seed=game["seed"]
    job=next(j for j in jobs if j["seed"]==seed)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert "contested_sprint" not in fs and "passing_target_comparison" in fs
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def ask(system,text):
        row=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if row:return json.loads(row[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):
        return ask(pair[0]["content"],pair[1]["content"])
    records=[]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];j=0
            for kind,t in sorted(((k,job[k]) for k in ("case","control")),key=lambda v:v[1]):
                while j<t:
                    raw=env.step(ids[rs[j]["action"]])[0][0];j+=1
                assert state(raw,game["view"],fs)==rs[t]["state"]
                snap=env.get_state();usual=rs[t]["reply"];f=situation(rs,t,usual);options=f["opts"]
                arms={};wanted={name:options[name] for name in ("usual","space","ease","pass") if name in options}
                for button in dict.fromkeys(wanted.values()):
                    env.set_state(snap);hist=list(rs[:t]);obs=raw;at=t
                    ownership=[];actions=[];start=rs[t]["state"];end_state=None
                    for at in range(t,t+HORIZON):
                        s=state(obs,game["view"],fs)
                        if button==usual:assert s==rs[at]["state"]
                        row=dict(frame=at,state=s);hist.append(row)
                        key=decide(dict(game,decisions=hist),at,choose)
                        if at==t:assert key==usual;key=button
                        if button==usual:assert key==rs[at]["reply"]
                        row.update(reply=key,action=keys[key]);actions.append(key)
                        obs=env.step(ids[keys[key]])[0][0]
                        end_state=state(obs,game["view"],fs)
                        if end_state["score"]!=start["score"]:break
                        if at<t+20:ownership.append((end_state["mode"],end_state["possession"]))
                    if button==usual:assert end_state==rs[at+1]["state"]
                    lost=teammate=False
                    for mode,(team,shirt) in ownership:
                        if mode!="normal":break
                        if team==1:lost=True;break
                        if team==0 and shirt!=start["active"]:teammate=True
                    gf,ga=(v-u for v,u in zip(end_state["score"],start["score"]))
                    arms[button]=dict(gf=gf,ga=ga,lost=lost,teammate=teammate,buttons="".join(actions),
                                      end_hash=state_hash(end_state))
                env.set_state(snap)
                records.append(dict(group=group,kind=kind,seed=seed,tick=t,options=wanted,
                                    state_hash=state_hash(rs[t]["state"]),arms=arms))
        finally:
            env.close();db.close()
    save(DEST/group/f"seed-{seed}.json",dict(records=records))


def main():
    DEST.mkdir(exist_ok=True)
    groups={g:candidates(g) for g in ("earlier","recent")}
    frozen_json(DEST/"design.json",dict(groups=groups,method="Select first controlled touches within ten seconds of a "
        "historical own-half-turnover goal. Pair each with the closest pre-concession, non-scoring-against reception "
        "in the same game in field position, ball and opponent distance, running speed and separation. From the identical "
        "native snapshot test the original, escape direction, sprint release, and short pass when offered. Only the one "
        "exploratory button is assigned. Recompute every subsequent Inkling decision and stop at the first goal or ten "
        "seconds. Reproduce the original states and all original choices. These enriched samples are for coaching."))
    report={}
    for group,jobs in groups.items():
        ps=[Path(j["path"]) for j in jobs]
        cp=(ps[0].parent/"sampler-checkpoint.txt").read_text().strip()
        assert all((p.parent/"sampler-checkpoint.txt").read_text().strip()==cp for p in ps)
        cache=DecisionCache(CACHE,"",cp)
        try:rs=collect(ps,group,cache,DEST,__file__)
        finally:cache.db.close()
        stats={}
        for kind in ("case","control"):
            hits=[r for r in rs if r["kind"]==kind]
            assert all(r["arms"][r["options"]["usual"]]["ga"]==(kind=="case") for r in hits)
            counts=Counter(starts=len(hits),branches=sum(len(r["arms"]) for r in hits))
            for name in ("space","ease","pass"):
                eligible=[r for r in hits if name in r["options"] and r["options"][name]!=r["options"]["usual"]]
                counts[name+"_tested"]=len(eligible)
                counts[name+"_goals_against_delta"]=sum(r["arms"][r["options"][name]]["ga"]-
                    r["arms"][r["options"]["usual"]]["ga"] for r in eligible)
            counts["possible_rescues"]=sum(r["arms"][r["options"]["usual"]]["ga"] and any(not x["ga"] for x in r["arms"].values()) for r in hits)
            stats[kind]=counts
        report[group]=stats
        save(DEST/"results.json",report)
        print(group,stats,flush=True)


def verify_job(job):
    from football_loop import state
    path,group=job;g=load_match(path);rs=g["decisions"]
    saved=json.loads((DEST/group/path.name.replace("match-","seed-")).read_text())["records"]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0];j=0
            for r in sorted(saved,key=lambda a:a["tick"]):
                while j<r["tick"]:
                    raw=env.step(ids[rs[j]["action"]])[0][0];j+=1
                assert state_hash(state(raw,g["view"],g["features"]))==r["state_hash"]
                snap=env.get_state()
                for key,result in r["arms"].items():
                    assert result["buttons"][0]==key
                    env.set_state(snap)
                    for k in result["buttons"]:
                        end=env.step(ids[keys[k]])[0][0]
                    assert state_hash(state(end,g["view"],g["features"]))==result["end_hash"]
                env.set_state(snap)
        finally:env.close()
    return sum(len(r["arms"]) for r in saved)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:run_engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1:2]==["--verify"]:
        from concurrent.futures import ProcessPoolExecutor
        groups=json.loads((DEST/"design.json").read_text())["groups"]
        tasks=[(Path(j["path"]),group) for group,jobs in groups.items() for j in jobs]
        with ProcessPoolExecutor(max_workers=4) as pool:tested=sum(pool.map(verify_job,tasks))
        save(DEST/"verified.json",dict(matches=len(tasks),snapshots=2*len(tasks),action_sequences=tested))
        print("Verified",tested,"action sequences",flush=True)
    else:main()
