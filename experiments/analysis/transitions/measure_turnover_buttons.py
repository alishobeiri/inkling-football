"""Measure goals after changing only the first turnover button in a real native replay."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import random
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_turnover_steps import OUT
from evaluate_inkling import DecisionCache,SCENARIO,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from player_context import messages_at
from sampling_protocol import policy_id
from test_central_break import SOURCE,CACHE,OUT as CENTRAL
from test_turnover_duels import DEST as DUELS
from turnover_steps import briefing

DEST=OUT/"single-button-outcomes"
HORIZON=150
TRAIN=SOURCE.parent/"matches/trained"


def run(job):
    from football_loop import football,state
    split,path=job
    target=DEST/split/path.name.replace("match-","seed-")
    if target.is_file():return
    g=load_match(path);seed=g["seed"];rows=g["decisions"]
    f=json.loads((SOURCE/"features.json").read_text())
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=10000)
    def lookup(system,text):
        val=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if val:
            return json.loads(val[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    regular=dict(g,features=f)
    variants={k:dict(g,features=dict(f,turnover_steps=dict(scope=k))) for k in ("all","anticipate")}
    groups=defaultdict(list)
    for t,r in enumerate(rows[:-HORIZON]):
        if r["state"]["mode"]!="normal":continue
        for k in ("anticipate","all"):
            cue=briefing(variants[k],t)
            if cue:
                # Adjacent candidate ticks in a single turnover form one opportunity.
                groups[k].append((t,cue));break
    cases=[];last=-100;openings={}
    for t,cue in sorted(c for group in groups.values() for c in group):
        if t-last>15:openings[t]=cue
        last=t
    names,idx,_=native_controls(*options(f))
    buttons={k:idx[name] for k,name in keys_for(*options(f)).items()}
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for t,r in enumerate(rows):
                if t in openings:
                    s=state(obs,12,f);assert s==r["state"]
                    cue,keys=openings[t];snap=env.get_state();h=rows[max(0,t-45):t]
                    normal=dict(regular,decisions=h+[dict(frame=t,state=s)])
                    a,b=messages_at(normal,len(h))
                    base=lookup(a["content"],b["content"])
                    if base in keys:
                        turn=next(k for k in keys if k!=base)
                        if "moving away from the ball" not in cue.split(base+"=")[1].split(" | ")[0]:
                            raise ValueError("Original response favors the turn already")
                        outcomes={}
                        for name,first in (("usual",base),("turn",turn)):
                            env.set_state(snap);ss=s;history=h;regain=None;entry=False;cover_ticks=0
                            for j in range(HORIZON):
                                if j==0:key=first
                                else:
                                    normal["decisions"]=history+[dict(frame=t+j,state=ss)]
                                    a,b=messages_at(normal,len(history))
                                    key=lookup(a["content"],b["content"])
                                history=(history+[dict(frame=t+j,state=ss,reply=key)])[-16:]
                                raw,_,done,_=env.step(buttons[key]);assert not done
                                ss=state(raw[0],12,f)
                                if regain is None and ss["mode"]=="normal" and ss["possession"][0]==0:regain=j+1
                                if (j<60 and regain is None and ss["possession"][0]==1 and ss["mode"]=="normal"
                                        and ss["ball"][0]*54.4< -37.9 and abs(ss["ball"][1]*83.6)<16):
                                    entry=True;cover_ticks+=1
                            outcomes[name]=dict(ga=ss["score"][1]-s["score"][1],gf=ss["score"][0]-s["score"][0],
                                                box=entry,box_ticks=cover_ticks,regain=regain)
                        env.set_state(snap)
                        scope=("forecast" if s["possession"][0]==-1 else "contest" if "challenge the next touch" in cue else "screen")
                        cases.append(dict(tick=t,shirt=s["active"],scope=scope,own_half=s["ball"][0]<0,
                                          prompt=cue,first=[base,turn],outcomes=outcomes))
                obs=env.step(idx[r["action"]])[0][0]
            assert list(map(int,obs["score"]))==g["score"]
        finally:env.close();db.close()
    save(target,dict(seed=seed,cases=cases))


def aggregate(cases,scope):
    out={k:Counter() for k in ("usual","turn")}
    for c in cases:
        if c["scope"]!=scope:continue
        for k,o in c["outcomes"].items():
            out[k].update(cases=1,ga=o["ga"],gf=o["gf"],box=int(o["box"]),regains_2s=int(o["regain"] is not None and o["regain"]<=20))
    return out


def collect(job,cache):
    split,path=job
    if (DEST/split/path.name.replace("match-","seed-")).exists():return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",split,str(path)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd=ROOT) as proc:
        for line in proc.stdout:
            system,text=json.loads(line)
            proc.stdin.write(json.dumps(cache.choose(text,system))+"\n");proc.stdin.flush()
        if proc.wait():raise RuntimeError(path)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    groups={"train":sorted(TRAIN.glob("match-*.json"))+sorted((CENTRAL/"confirmation/usual").glob("match-*.json")),
            "test":sorted((DUELS/"confirmation/usual").glob("match-*.json"))}
    assert len(groups["train"])==80 and len(groups["test"])==40
    DEST.mkdir(exist_ok=True,parents=True)
    save(DEST/"design.json",dict(horizon=HORIZON,design="Take the first eligible tick of each turnover at least 16 ticks apart. Compare a single earlier turn with the original button from the identical native state. Both arms then follow the same existing hosted policy on their own states. Separate in advance into a reachable opponent touch, a forecast interception, or screening a teammate. Train on 80 different seeds and repeat on 40 reserved seeds. Goals conceded and goals scored take precedence over first-step direction or early regains.",seeds={k:[int(p.stem.split("-")[-1]) for p in v] for k,v in groups.items()}))
    for split,paths in groups.items():
        (DEST/split).mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda p:collect((split,p),cache),paths))
        cases=[c for p in sorted((DEST/split).glob("seed-*.json")) for c in json.loads(p.read_text())["cases"]]
        summary={scope:aggregate(cases,scope) for scope in ("forecast","contest","screen")}
        save(DEST/f"{split}.json",summary);print(split,summary,flush=True)
    cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:run((sys.argv[2],Path(sys.argv[3])))
    else:main()
