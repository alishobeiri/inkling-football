"""Compare the first native buttons for covering separate opponents from identical earlier match states."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from test_marking_assignments import OUT as PROJECT, settings
from test_restart_flight import ROOT, CACHE, SCENARIO, SOURCE, OUT as FLIGHT
from evaluate_inkling import DecisionCache, simulator_slot
from marking_assignments import assignments, briefing
from marking_board import distances
from match_store import load_match, save
from phase_controls import native_controls, keys_for, options
from player_context import messages_at
from sampling_protocol import policy_id

OUT=PROJECT/"paired-first-buttons"
HORIZON=140


def engine(group,path):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    games={m:dict(g,features=settings(m)) for m in ("mark","lane")}
    history_game=dict(g)
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)

    @lru_cache(maxsize=5000)
    def choose(system,prompt):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system,prompt]),flush=True)
        return json.loads(input())

    starts={}
    last=-100
    for i,row in enumerate(rows[:-HORIZON]):
        s=row["state"]
        roles=assignments(s)
        if roles is None:
            continue
        opening=i-last>32
        last=i
        if not opening:
            continue
        keys={"original":row["reply"]}
        for name,pol in games.items():
            cue=briefing(pol,i)
            if cue:
                # Native button associated with this proposed movement, independent of menu order.
                for k in cue[1]:
                    label=cue[0].split(k+"=")[1].split(" | ")[0]
                    if " in their passing lane" in label or " on the goal side" in label:
                        keys[name]=k
        if len(set(keys.values()))>1:
            starts[i]=roles,keys
    names,index,_=native_controls(*options(fs))
    buttons={k:index[v] for k,v in keys_for(*options(fs)).items()}
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for i,row in enumerate(rows):
                if i in starts:
                    roles,keys=starts[i]
                    start=state(obs,12,fs)
                    assert start==row["state"]
                    snap=env.get_state()
                    outcomes={}
                    for key in set(keys.values()):
                        env.set_state(snap)
                        st=start
                        hist=rows[max(0,i-90):i]
                        attacking=True
                        box=False
                        regain=None
                        scored_in_attack=False
                        for j in range(HORIZON):
                            if j:
                                if key==row["reply"]:
                                    button=rows[i+j]["reply"]
                                else:
                                    history_game["decisions"]=hist+[dict(frame=i+j,state=st)]
                                    a,b=messages_at(history_game,len(hist))
                                    button=choose(a["content"],b["content"])
                            else:
                                button=key
                            hist=(hist+[dict(frame=i+j,state=st,reply=button)])[-90:]
                            raw,_,done,_=env.step(buttons[button])
                            assert not done
                            st=state(raw[0],12,fs)
                            if key==row["reply"]:
                                assert st==rows[i+j+1]["state"]
                            if attacking:
                                if st["score"][1]>start["score"][1]:
                                    scored_in_attack=True
                                if st["possession"][0]==0:
                                    regain=j+1
                                if st["score"]!=start["score"] or regain or st["mode"]!="normal":
                                    attacking=False
                                elif st["possession"][0]==1 and st["ball"][0]*54.4 < -37.9 and abs(st["ball"][1]*83.6)<20.16:
                                    box=True
                        outcomes[key]=dict(gf=st["score"][0]-start["score"][0],ga=st["score"][1]-start["score"][1],
                                           goal_in_attack=scored_in_attack,box=box,regain=regain)
                    env.set_state(snap)
                    records.append(dict(tick=i,facts=distances(start,roles),keys=keys,
                                        held=row["state"]["sticky"],outcomes=outcomes))
                obs=env.step(buttons[row["reply"]])[0][0]
            assert list(map(int,obs["score"]))==g["score"]
        finally:
            env.close()
            db.close()
    save(OUT/group/f"seed-{seed}.json",dict(seed=seed,records=records))


def collect(path,group,cache):
    if (OUT/group/path.name.replace("match-","seed-")).exists():
        return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",group,str(path)],
                          cwd=ROOT,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
        for line in worker.stdout:
            a,b=json.loads(line)
            worker.stdin.write(json.dumps(cache.choose(b,a))+"\n")
            worker.stdin.flush()
        if worker.wait():
            raise RuntimeError(path)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    groups={"training":sorted((FLIGHT/"development/meet").glob("match-*.json"))+sorted((FLIGHT/"confirmation/meet").glob("match-*.json")),
            "test":sorted((SOURCE.parents[2]/"combined-defense/development/meet").glob("match-*.json"))}
    assert len(groups["training"])==60 and len(groups["test"])==32
    if "--additional" in sys.argv:
        groups={"training-extra":sorted((SOURCE.parents[2]/"onside-and-free-kicks/development/meet").glob("match-*.json"))+
                sorted((PROJECT/"development/original").glob("match-*.json")),
                "reserved-extra":sorted((PROJECT/"confirmation/original").glob("match-*.json"))+
                sorted((SOURCE.parents[2]/"contested-regain/development/original").glob("match-*.json"))}
        assert len(groups["training-extra"])==52 and len(groups["reserved-extra"])==60
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    OUT.mkdir(exist_ok=True)
    design="additional-design.json" if "--additional" in sys.argv else "design.json"
    save(OUT/design,dict(horizon=HORIZON,groups={k:[p.stem for p in ps] for k,ps in groups.items()},
        method="Take the first eligible assignment after 32 ticks without one. Each distinct first button acts on the identical "
        "native snapshot. For every subsequent tick in the 14-second branch, use the unchanged hosted free-kick policy. "
        "The original branch must reproduce every observation. Training and test seeds are disjoint."))
    try:
        for group,paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(lambda p:collect(p,group,cache),paths))
            cases=[c for p in sorted((OUT/group).glob("seed-*.json")) for c in json.loads(p.read_text())["records"]]
            report={}
            for mode in ("original","mark","lane"):
                counts=Counter()
                for c in cases:
                    k=c["keys"].get(mode,c["keys"]["original"])
                    a=c["outcomes"][k]
                    counts.update(events=1,changed=k!=c["keys"]["original"],gf=a["gf"],ga=a["ga"],
                                  goal_in_attack=a["goal_in_attack"],box=a["box"],regain_3s=a["regain"] is not None and a["regain"]<=30)
                report[mode]=counts
            save(OUT/f"{group}.json",report)
            print(group,report,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if "--engine" in sys.argv:
        engine(sys.argv[2],Path(sys.argv[3]))
    else:
        main()
