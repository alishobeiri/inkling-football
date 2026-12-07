"""Test the central defender's ground outlet on complete medium fixtures."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import subprocess
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from match_analysis import score_totals
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from protect_lead_pass import decide
from sampling_protocol import policy_id
from test_outlet_before_defensive_lob import OUT as PARENT,offer,opening,follow
from trace_native_concessions import OUT as NATIVE

OUT=PARENT/"complete-medium"
GROUPS=("development","confirmation")


def files(stage):
    path=NATIVE.parent/"progressive-onside-outlet/keep-aim-through-contact/full-matches"/stage/"medium/usual"
    return sorted(path.glob("match-*.json"))


def first(path):
    game=load_match(path)
    for i,row in enumerate(game["decisions"]):
        if offer(game["decisions"],i,row["reply"]):
            return game["seed"],i,game["score"]
    return game["seed"],None,game["score"]


def setup(game,path):
    from football_loop import football
    fs=game["features"]
    action_set,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs)); seed=game["seed"]
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    env=football.create_environment(env_name=scenario,representation="raw",other_config_options=dict(
        action_set=action_set,game_engine_random_seed=seed,episode_number=seed%2,
        render_resolution_x=960,render_resolution_y=540))
    return env,keys,ids


def state_hash(state):
    return sha256(json.dumps(state,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def engine(path,stage):
    from football_loop import state
    game=load_match(path);rows=game["decisions"];features=game["features"];seed=game["seed"]
    start=next(t for n,t,_ in json.loads((OUT/(stage+"-openings.json")).read_text()) if n==seed)
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):
        return ask(pair[0]["content"],pair[1]["content"])
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            hist=rows[:start].copy()
            for r in hist:
                raw=env.step(ids[r["action"]])[0][0]
            s=state(raw,12,features)
            assert rows[start]["state"]==s
            event=None;open_tick=-10;events=[];changes=[];hashes={}
            for i in range(start,len(rows)):
                if i%100==0:hashes[str(i)]=state_hash(s)
                if not changes:
                    assert rows[i]["state"]==s
                hist.append(dict(frame=i,state=s))
                key=decide(dict(game,decisions=hist),i,choose)
                if not changes:
                    assert rows[i]["reply"]==key
                button=key
                if event and i-open_tick<=8:
                    button=follow(hist,open_tick,i,key,event,ask)
                else:
                    event=offer(hist,i,key)
                    if event:
                        open_tick=i
                        button=opening(hist,i,key,event,ask)
                        events.append(dict(tick=i,original=key,chosen=button,target=event["target"]))
                if button!=key:
                    changes.append([i,key,button])
                hist[-1].update(reply=button,action=keys[button])
                raw,_,done,_=env.step(ids[keys[button]])
                s=state(raw[0],12,features)
                if done:
                    break
            assert done and len(hist)==3001 and i==len(rows)-1 and events[0]["tick"]==start
            if not changes:
                assert s==game["final_state"]
        finally:
            env.close();db.close()
    out=dict(seed=seed,usual=game["score"],ground=s["score"],events=events,changes=changes,
             actions="".join(r["reply"] for r in hist),hashes=hashes,final_hash=state_hash(s))
    save(OUT/stage/f"seed-{seed}.json",dict(records=[out]))


def verify(job):
    from football_loop import state
    path,record=job
    game=load_match(path);features=game["features"]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for i,button in enumerate(record["actions"]):
                if str(i) in record["hashes"]:
                    assert state_hash(state(raw,12,features))==record["hashes"][str(i)]
                raw,_,done,_=env.step(ids[keys[button]])
                raw=raw[0]
                assert done==(i==3000)
            final=state(raw,12,features)
            assert len(record["actions"])==3001 and final["score"]==record["ground"] and state_hash(final)==record["final_hash"]
        finally:
            env.close()
    return record["seed"]


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    groups={s:[p.name for p in files(s)] for s in GROUPS}
    assert len(set(groups["development"]+groups["confirmation"]))==40
    frozen_json(OUT/"design.json",dict(groups=groups,method="Judge full-time scores because the preceding short replay improved goals allowed but reduced completions and goals for. These 40 separate fixtures have the identical frozen hosted checkpoint and incumbent prompt. Scan for each first qualifying opportunity without results; if none the incumbent trajectory is identical. At an opening and for up to eight following ticks Inkling chooses from the displayed keys. Apply the same rule on subsequent openings and play until time expires. Verify every played alternate action by an independent native replay. To qualify for a fresh test require at least as many wins and clean wins in both cohorts, no more goals against in either, and strictly fewer goals against overall with at least 90% of original scoring."))
    paths=files(stage)
    with ProcessPoolExecutor(max_workers=3) as pool:
        starts=list(pool.map(first,paths))
    frozen_json(OUT/(stage+"-openings.json"),[list(v) for v in starts])
    eligible={seed for seed,i,_ in starts if i is not None}
    changed_paths=[p for p in paths if int(p.stem[6:]) in eligible]
    db=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        records=collect(changed_paths,stage,db,OUT,__file__)
    finally:
        db.db.close()
    by_seed={r["seed"]:r for r in records}
    assert set(by_seed)==eligible
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify",stage],check=True)
    verified=json.loads((OUT/(stage+"-verified.json")).read_text())
    assert set(verified)==eligible
    results=[dict(seed=seed,usual=score,ground=by_seed[seed]["ground"] if seed in eligible else score) for seed,i,score in starts]
    scores={arm:score_totals([r[arm] for r in results]) for arm in ("usual","ground")}
    save(OUT/(stage+".json"),dict(scores=scores,results=results,eligible=len(eligible),verified=verified,
                                 changed_games=sum(bool(r["changes"]) for r in records)))
    print(stage,len(eligible),scores,flush=True)


def compare():
    cohorts=[json.loads((OUT/(stage+".json")).read_text()) for stage in GROUPS]
    r=[case for group in cohorts for case in group["results"]]
    assert len({case["seed"] for case in r})==len(r)==40
    for group in cohorts:
        assert len(set(group["verified"]))==group["eligible"]
    scores={arm:score_totals([case[arm] for case in r]) for arm in ("usual","ground")}
    a,b=scores["ground"],scores["usual"]
    passed=all(g["scores"]["ground"]["wins"]>=g["scores"]["usual"]["wins"]
               and g["scores"]["ground"]["clean_wins"]>=g["scores"]["usual"]["clean_wins"]
               and g["scores"]["ground"]["goals_against"]<=g["scores"]["usual"]["goals_against"]
               for g in cohorts) and a["goals_against"]<b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"]
    save(OUT/"comparison.json",dict(scores=scores,eligible=sum(g["eligible"] for g in cohorts),
                                    changed_games=sum(g["changed_games"] for g in cohorts),
                                    changed_scorelines=sum(case["usual"]!=case["ground"] for case in r),
                                    passed=passed))
    print("Combined",scores,"advance",passed)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=="--verify":
        stage=sys.argv[2]
        jobs=[]
        for p in files(stage):
            f=OUT/stage/p.name.replace("match-","seed-")
            if f.is_file():
                jobs.append((p,json.loads(f.read_text())["records"][0]))
        with ProcessPoolExecutor(max_workers=3) as pool:
            save(OUT/(stage+"-verified.json"),list(pool.map(verify,jobs)))
    elif sys.argv[1]=="--compare":
        compare()
    else:
        for stage in sys.argv[1:]:
            run(stage)
