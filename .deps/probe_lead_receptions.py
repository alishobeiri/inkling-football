"""Compare directional buttons at matched pre-contact snapshots in native hard football."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json,sys

from collect_hard_defense_rl import OUT as PARENT
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from lead_reception import read,headings,vectors
from match_store import load_match,save
from qualify_outlet_pass_memory import OUT as HELD,GROUPS as HELD_SEEDS
from short_pass_projection import UNIT
from test_scoreless_build_out import OUT as DEV,GROUPS as DEV_SEEDS

OUT=PARENT/"clean-lead-receptions"
HORIZON=80


def files():
    return {name:[p/g/"usual"/f"match-{s}.json" for g,seeds in sets.items() for s in seeds]
            for name,p,sets in (("development",DEV,DEV_SEEDS),("validation",HELD,HELD_SEEDS))}


def possible(rows,i):
    if rows[i]["reply"] not in UNIT:
        return
    return read(rows[i]["state"])


def starts(g):
    rows=g["decisions"];found=[];last=-25
    for i in range(len(rows)-HORIZON):
        event=possible(rows,i)
        if event and i-last>=18:
            found.append((i,event));last=i
    rng=Random(78913+g["seed"]);rng.shuffle(found);chosen={}
    for i,event in found:
        if all(abs(i-j)>=HORIZON for j in chosen):
            chosen[i]=event
        if len(chosen)==12:break
    return chosen,len(found)


def rollout(env,ids,keys,g,tick,first):
    rows=g["decisions"];score=rows[tick]["state"]["score"];live=True
    own=opp=box=streak=0;secured=controlled=False;lost=False
    for j in range(HORIZON):
        k=first if j==0 else rows[tick+j]["reply"]
        raw=env.step(ids[keys[k]])[0][0]
        side=int(raw["ball_owned_team"])
        live=live and int(raw["game_mode"])==0 and list(raw["score"])==score
        if live and j<30:
            own+=side==0;opp+=side==1
            streak=streak+1 if side==0 else 0
            secured |= streak>=5
            lost |= controlled and side==1
            controlled |= side==0
        box+=live and side==1 and raw["ball"][0]<-.68 and abs(raw["ball"][1])<.24
    gf,ga=[int(v)-w for v,w in zip(raw["score"],score)]
    return dict(gf=gf,ga=ga,secure=bool(secured),own=own,opp=opp,box=int(box),regained=bool(controlled),lost=bool(lost)),raw


def run(job):
    from football_loop import state
    group,path=job;out=OUT/group/path.name
    if out.exists():return
    g=load_match(path);rs=g["decisions"];cases,total=starts(g);records=[]
    if cases:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for i,r in enumerate(rs[:max(cases)+1]):
                    if i in cases:
                        assert state(raw,g["view"],g["features"])==r["state"]
                        snap=env.get_state();f=cases[i];arms={}
                        for k in UNIT:
                            env.set_state(snap);arms[k],end=rollout(env,ids,keys,g,i,k)
                            if k==r["reply"]:assert state(end,g["view"],g["features"])==rs[i+HORIZON]["state"]
                        records.append(dict(seed=g["seed"],tick=i,usual=r["reply"],phase=f["side"],geometry=headings(f),
                            features=vectors(f),arms=arms))
                        env.set_state(snap)
                    raw=env.step(ids[r["action"]])[0][0]
            finally:env.close()
    save(out,dict(seed=g["seed"],eligible=total,records=records))


if __name__=="__main__":
    groups=files()
    assert not {p.name for p in groups["development"]}.intersection(p.name for p in groups["validation"])
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in ps] for g,ps in groups.items()},
        method="Use only the live ball, players, possession, score and motion to select a close contest before the first "
        "controlled touch. Compare all eight directions from exactly the same native snapshot. Replay the archived "
        "inputs after that single decision for eight seconds. Sample up to 12 nonoverlapping windows per game. "
        "Measure goal difference, secure possession, opponent box time and possession fraction from every opening. "
        "Fit only on development. Check a frozen action ranking on separate seeds, then test a hosted player in full games."))
    jobs=[]
    for group in sys.argv[1:] or groups:
        (OUT/group).mkdir(exist_ok=True);jobs.extend((group,p) for p in groups[group])
    with ProcessPoolExecutor(max_workers=5) as pool:list(pool.map(run,jobs))
