"""Collect action rewards from identical hard-match snapshots without using future state to select them."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
import json

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_defense_rl import SYSTEM,choice
from match_store import load_match,save

BASE=ROOT/"runs/hard-development/keeper-cover-hard-18625"
OUT=ROOT/"runs/hard-development/defensive-reinforcement-01"
HORIZON=80
FRESH=list(range(18705,18725))


def files():
    old=next(p.parent for p in (ROOT/"runs/hard-development").rglob("match-16785.json")
             if p.parent.name=="usual" and p.parent.parent.name=="hard")
    return {"train":[old/f"match-{s}.json" for s in range(16785,16821)]+[BASE/f"match-{s}.json" for s in range(18625,18645,2)],
            "validation":[BASE/f"match-{s}.json" for s in range(18626,18645,2)]}


def indices(g):
    starts=[];rows=g["decisions"]
    for i,r in enumerate(rows[:-HORIZON]):
        if r.get("target_comparison"):
            continue
        if (cue:=choice(rows,i,r["reply"])) is not None:
            starts.append((i,cue))
    Random(62291+g["seed"]).shuffle(starts)
    chosen={}
    for i,cue in starts:
        if all(abs(i-j)>=45 for j in chosen):
            chosen[i]=cue
        if len(chosen)==14:
            break
    return chosen


def simulate(env,keys,ids,g,t,k):
    from football_loop import state
    rows=g["decisions"];start=rows[t]["state"];before=start["score"];unbroken=True;streak=0;secure=False;danger=0
    for j in range(HORIZON):
        key=k if j==0 else rows[t+j]["reply"]
        raw=env.step(ids[keys[key]])[0][0]
        if j<40:
            unbroken=unbroken and not int(raw["game_mode"]) and list(raw["score"])==before
            streak=streak+1 if unbroken and raw["ball_owned_team"]==0 else 0
            secure=secure or streak>=5
            danger+=int(unbroken and raw["ball_owned_team"]==1 and raw["ball"][0]<-.68 and abs(raw["ball"][1])<.24)
    gf,ga=[int(v)-b for v,b in zip(raw["score"],before)]
    reward=gf-ga+.12*int(secure)-.08*danger/40
    return dict(reward=round(reward,5),gf=gf,ga=ga,secure=secure,danger= danger,
                end=state_hash(state(raw,g["view"],g["features"])))


def collect(job):
    from football_loop import state
    group,path=job;dest=OUT/group/path.name
    if dest.is_file():return
    g=load_match(path);rows=g["decisions"];starts=indices(g);results=[]
    assert json.loads((path.parent/"settings.json").read_text())["scenario"]=="11_vs_11_hard_stochastic"
    if starts:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t,r in enumerate(rows[:max(starts)+1]):
                    if t in starts:
                        assert state(raw,g["view"],g["features"])==r["state"]
                        text,tag=starts[t];snap=env.get_state();outcomes={}
                        for key in tag["keys"]:
                            env.set_state(snap);outcomes[key]=simulate(env,keys,ids,g,t,key)
                        assert outcomes[r["reply"]]["end"]==state_hash(rows[t+HORIZON]["state"])
                        results.append(dict(seed=g["seed"],tick=t,text=text,usual=r["reply"],outcomes=outcomes))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(dest,results)


if __name__=="__main__":
    groups=files();OUT.mkdir(exist_ok=True)
    for group in groups:(OUT/group).mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(files={g:list(map(str,ps)) for g,ps in groups.items()},fresh=FRESH,system=SYSTEM,
        reward="8-second goals for minus goals against + 0.12 for five consecutive frames of recovered possession "
        "within four seconds - 0.08 times the fraction of those four seconds an opponent controls the ball deep and central.",
        method="Compare all displayed first buttons from each saved simulator state. Hold subsequent archived inputs fixed. "
        "Sample at most fourteen windows per match by seed without access to outcomes. Train only on training games. "
        "Evaluate Tinker action probabilities and a live frozen player on unseen hard games; reserve all fresh seeds "
        "from training and policy selection. Compare full-match goal difference, goals conceded and clean wins."))
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(collect,[(g,p) for g,ps in groups.items() for p in ps]))
    for g in groups:
        records=[r for p in (OUT/g).glob('match-*.json') for r in json.loads(p.read_text())]
        print(g,len(records),sum(len(set(v['reward'] for v in r['outcomes'].values()))>1 for r in records),flush=True)
