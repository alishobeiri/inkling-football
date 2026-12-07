"""Replay each offered first button from one native state and let hosted Inkling react thereafter."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from central_break import briefing
from evaluate_inkling import DecisionCache,SCENARIO,simulator_slot
from match_store import load_match,save
from player_context import messages_at
from sampling_protocol import policy_id
from test_central_break import SOURCE, OUT as EXPERIMENT, CACHE, configuration

OUT=EXPERIMENT/"paired-buttons"
HORIZON=160
TRAIN=SOURCE.parent/"matches/trained"


def play(path,split):
    from football_loop import football,state
    from phase_controls import native_controls,keys_for
    original=load_match(path)
    rows=original["decisions"]; seed=original["seed"]
    regular=dict(original,features=configuration("usual"))
    candidate=dict(original,features=configuration("switch"))
    reverse=dict(candidate,features=dict(candidate["features"],central_break=dict(
        candidate["features"]["central_break"],reverse=True)))
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2500)
    def key(system,text):
        saved=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                         (policy_id(checkpoint,system),text)).fetchone()
        if saved:return json.loads(saved[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(policy):
        system,prompt=messages_at(policy,len(policy["decisions"])-1)
        return key(system["content"],prompt["content"])
    settings=candidate["features"]
    names,indices,_=native_controls(False,True,False)
    buttons={k:indices[name] for k,name in keys_for(False,True,False).items()}
    groups=defaultdict(list);last=0
    for t,r in enumerate(rows[:-HORIZON]):
        s=r["state"]
        if s["mode"]!="normal" or s["possession"][0]==0:last=t
        menu=briefing(candidate,t)
        if menu:groups[last].append(t)
    rng=random.Random(seed+671501)
    ticks=sorted(rng.sample([rng.choice(x) for x in groups.values()],min(14,len(groups))))
    selected=set(ticks);cases=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for t,r in enumerate(rows):
                if t in selected:
                    obs=state(raw,12,settings)
                    assert obs==r["state"]
                    history=rows[max(0,t-16):t]
                    for game in (candidate,regular,reverse):game["decisions"]=history+[dict(state=obs)]
                    normal,options=briefing(candidate,len(history))
                    backward,_=briefing(reverse,len(history))
                    baseline=choose(regular);model=choose(candidate);rev=choose(reverse)
                    snapshot=env.get_state();outcomes={}
                    for first in dict.fromkeys((*options,baseline,model,rev)):
                        env.set_state(snapshot);s=obs;h=history;regain=None;exposure=0;box=False;first_shirt=None
                        for j in range(HORIZON):
                            # All branches have the same reactive continuation. For the first second
                            # the defender can respond to who now controls the shirt and to the live run.
                            policy=candidate if j<10 else regular
                            policy["decisions"]=h+[dict(frame=t+j,state=s)]
                            k=first if j==0 else choose(policy)
                            h=(h+[dict(frame=t+j,state=s,reply=k)])[-16:]
                            nxt,_,done,_=env.step(buttons[k]);assert not done
                            s=state(nxt[0],12,settings)
                            if j==0:first_shirt=s["active"]
                            if s["mode"]=="normal" and s["possession"][0]==0 and regain is None:
                                regain=j+1
                            central=(s["mode"]=="normal" and s["possession"][0]==1 and
                                     s["ball"][0]*54.4 < -37.9 and abs(s["ball"][1]*83.6)<16)
                            if j<60 and central:
                                exposure+=1
                                if regain is None:box=True
                        outcomes[first]=dict(ga=s["score"][1]-obs["score"][1],gf=s["score"][0]-obs["score"][0],
                                box_before_regain=box,box_ticks=exposure,first_regain=regain,first_shirt=first_shirt)
                    env.set_state(snapshot)
                    cases.append(dict(tick=t,shirt=obs["active"],menu=list(options),prompt=normal,reverse_prompt=backward,
                                     usual=baseline,model=model,reversed=rev,outcomes=outcomes))
                raw=env.step(indices[r["action"]])[0][0]
            assert list(map(int,raw["score"]))==original["score"]
        finally:
            env.close()
            db.close()
    save(OUT/split/f"seed-{seed}.json",dict(seed=seed,cases=cases))


def collect(job,cache):
    split,path=job
    dest=OUT/split/f"seed-{path.stem.split('-')[-1]}.json"
    if dest.is_file():return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",split,str(path)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,cwd=ROOT) as proc:
        for line in proc.stdout:
            system,txt=json.loads(line)
            proc.stdin.write(json.dumps(cache.choose(txt,system))+"\n");proc.stdin.flush()
        if proc.wait():raise RuntimeError((split,path))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(parents=True,exist_ok=True)
    sources={"train":sorted(TRAIN.glob("match-*.json")),
             "held-out":sorted((EXPERIMENT/"development/usual").glob("match-*.json"))}
    if len(sources["train"])!=40:raise ValueError("Expected forty complete training trajectories")
    sources["held-out"]=[EXPERIMENT/"development/usual"/f"match-{s}.json" for s in range(10001,10021)]
    save(OUT/"design.json",dict(horizon=HORIZON,seed_groups={k:[int(p.stem.split("-")[-1]) for p in v] for k,v in sources.items()},
         sampling="Sample one opening per opponent possession, up to 14 per match, before inspecting future outcomes. All offered buttons start from the identical native snapshot. For the first ten ticks both arms receive the same central-break context, then both use the available-action passing checkpoint. Each subsequent button is the hosted model's response to that arm's current state."))
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for split,paths in sources.items():
            (OUT/split).mkdir(exist_ok=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda p:collect((split,p),cache),paths))
            examples=[c for p in paths for c in json.loads((OUT/split/f"seed-{p.stem.split('-')[-1]}.json").read_text())["cases"]]
            counts=Counter()
            for c in examples:
                counts["windows"]+=1;counts["switch_offered"]+="w" in c["menu"];counts["model_chose_switch"]+=c["model"]=="w"
                counts["order_stable"]+=c["model"]==c["reversed"]
                outcomes=[c["outcomes"][k] for k in c["menu"]]
                counts["changes_concessions"]+=len({o["ga"] for o in outcomes})>1
                counts["changes_goals_scored"]+=len({o["gf"] for o in outcomes})>1
            save(OUT/f"{split}.json",counts);print(split,counts,flush=True)
    finally:cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:play(Path(sys.argv[3]),sys.argv[2])
    else:main()
