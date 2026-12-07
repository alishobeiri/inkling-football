"""Compare legal first-touch alternatives from the same hard-match snapshots."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
from collections import Counter
import json

from audit_first_hard_concessions import OUT,folders
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from hard_first_touch import situation
from match_store import load_match,save

DEST=OUT/"first-touch-rollouts"
HORIZON=100


def branch(env,keys,ids,game,i,key):
    rows=game["decisions"];start=rows[i]["state"];score=start["score"];secure=lost=teammate=False
    streak=0;first=None;live=True
    for j in range(HORIZON):
        k=key if j==0 else rows[i+j]["reply"]
        raw=env.step(ids[keys[k]])[0][0]
        side=int(raw["ball_owned_team"]);n=int(raw["ball_owned_player"])
        live=live and list(raw["score"])==score and int(raw["game_mode"])==0
        if j<20 and live:
            if side>=0 and first is None:first=[j+1,side,n]
            lost=lost or side==1
            teammate=teammate or (not lost and side==0 and n!=start["active"])
            streak=streak+1 if side==0 and not lost else 0
            secure=secure or streak>=6
    gf,ga=(int(x)-y for x,y in zip(raw["score"],score))
    return dict(gf=gf,ga=ga,lost=lost,secure=secure,teammate=teammate,first=first),raw


def sample(rows,seed):
    prior={"approach":-20,"receipt":-20};events={k:[] for k in prior}
    for i,r in enumerate(rows[:-HORIZON]):
        if r["state"]["score"][1]:break
        if r.get("target_comparison"):continue
        f=situation(rows,i,r["reply"])
        if f and i-prior[f["phase"]]>=16:
            events[f["phase"]].append((i,f))
        if f:prior[f["phase"]]=i
    rng=Random(49909+seed)
    return dict(row for batch in events.values() for row in rng.sample(batch,min(8,len(batch))))


def collect(job):
    from football_loop import state
    group,path=job;dest=DEST/group/path.name
    if dest.exists():return
    game=load_match(path);rows=game["decisions"];starts=sample(rows,game["seed"]);records=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rows[:max(starts)+1]):
                    if i in starts:
                        f=starts[i];assert state(raw,game["view"],game["features"])==r["state"]
                        snap=env.get_state();arms={}
                        for k in dict.fromkeys(f["opts"].values()):
                            env.set_state(snap)
                            arms[k],end=branch(env,keys,ids,game,i,k)
                            if k==r["reply"]:assert state(end,game["view"],game["features"])==rows[i+HORIZON]["state"]
                        records.append(dict(seed=game["seed"],tick=i,phase=f["phase"],x=f["x"],options=f["opts"],arms=arms))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(dest,records)


if __name__=="__main__":
    groups={g:[p for d in ds for p in sorted(d.glob("match-*.json"))] for g,ds in folders().items()}
    assert len(groups["recent"])==40 and len(groups["earlier"])==60
    for group in groups:(DEST/group).mkdir(parents=True,exist_ok=True)
    frozen_json(DEST/"design.json",dict(groups={g:list(map(str,ps)) for g,ps in groups.items()},
        method="Learn on the earlier sixty hard games and check on the most recent forty. Draw at most eight "
        "distinct contested approaches and eight first possessions per game, before the opponent scores. "
        "No sampling on later outcomes. Replay one alternate button and then the archived buttons for ten "
        "seconds. Track score, possession lost during the next two seconds, six consecutive owned frames "
        "and a clean next teammate. Test the resulting cue in separately seeded, closed-loop hard matches."))
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(collect,[(g,p) for g in ("earlier","recent") for p in groups[g]]))
    for g in groups:
        rs=[r for f in (DEST/g).glob("match-*.json") for r in json.loads(f.read_text())]
        print(g,Counter(r["phase"] for r in rs),sum(len(r["arms"]) for r in rs),flush=True)
