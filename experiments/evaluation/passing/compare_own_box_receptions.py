"""Test a choice of first-touch direction after our team last touched the loose ball."""
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_regain_first_headings import OUT as PRIOR, player as previous, run
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from regain_first_heading import cue
from sampling_protocol import policy_id

OUT = PRIOR / "own-box-receptions"
SEEDS = {"development": list(range(17765,17785)), "confirmation": list(range(17785,17805))}
CASES = ((602829789,1349,1368),(908914017,2890,2944))


def player(mode):
    base = previous("space")
    if mode=="usual":
        return base
    target=OUT/"player"
    target.mkdir(exist_ok=True)
    cfg=json.loads((base/"features.json").read_text())
    cfg["passing_target_comparison"]["arrival_heading"]="space_own_box"
    frozen_json(target/"features.json",cfg)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (target/n).is_file():
            shutil.copyfile(base/n,target/n)
        assert (target/n).read_bytes()==(base/n).read_bytes()
    return target


def design():
    OUT.mkdir(exist_ok=True)
    folder=Path(json.loads((PRIOR/"qualification.json").read_text())["path"])
    selected=[]
    for seed,loss,goal in CASES:
        g=load_match(folder/f"match-{seed}.json")
        rs=g["decisions"]
        for i in range(loss-30,loss+1):
            r=rs[i];base=r.get("target_comparison",{}).get("original",r["reply"])
            new=cue(rs,i,base,"space_own_box")
            if new and "previous_ours" in new[1]:
                selected.append(dict(seed=seed,loss=loss,goal=goal,begin=i,example=new[0]))
                break
    assert len(selected)==len(CASES)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,source=str(folder),selected=selected,
        method="Two exploratory states selected because they preceded the only own-half-turnover goals in the official test. Both involve our own loose ball and an outfield recipient inside our penalty area with a nearby marker. Restore the earliest additional cue in the last three seconds before each loss. Compare the previous prompt and the extended trigger, with hosted Inkling freely choosing every button. Track goals through 30 seconds or the final whistle. Advance to 20 completely new paired full medium matches only if there are fewer concessions across the two and no fewer goals scored. Require a gain by the established joint win, clean win and goal-difference criteria before a further 20 fresh fixtures and official qualification."))
    player("box")


def engine(path):
    from football_loop import state
    from passing_target_comparison import decide
    g=load_match(path);rows=g["decisions"]
    case=next(c for c in json.loads((OUT/"design.json").read_text())["selected"] if c["seed"]==g["seed"])
    i=case["begin"];fs=g["features"]
    test=json.loads((OUT/"player/features.json").read_text())
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def lookup(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def ask(messages):
        return lookup(messages[0]["content"],messages[1]["content"])
    arms={}
    with simulator_slot():
        core,keys,ids=setup(g,path)
        try:
            raw=core.reset()[0]
            for row in rows[:i]:
                raw=core.step(ids[row["action"]])[0][0]
            initial=state(raw,12,fs);assert initial==rows[i]["state"]
            snapshot=core.get_state()
            for mode,policy in (("usual",fs),("box",test)):
                env,_,_=setup(g,path)
                try:
                    env.reset();env.set_state(snapshot);s=initial;hist=rows[:i].copy();opts=[];seq=[];checks={}
                    for j in range(i,min(len(rows),i+300)):
                        hist.append(dict(frame=j,state=s))
                        key=decide(dict(g,features=policy,decisions=hist),j,ask)
                        if mode=="usual":
                            assert s==rows[j]["state"] and key==rows[j]["reply"]
                        tag=hist[-1].get("target_comparison",{})
                        if "previous_ours" in tag:
                            opts.append(dict(tick=j,original=tag["original"],offered=tag["alternative"],chosen=key))
                        hist[-1].update(reply=key,action=keys[key]);seq.append(key)
                        raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                        if j-i+1 in (1,20,100,300) or j==len(rows)-1:
                            checks[str(j-i+1)]=state_hash(s)
                    arms[mode]=dict(goals=[s["score"][k]-initial["score"][k] for k in (0,1)],keys="".join(seq),checks=checks,cues=opts)
                    if mode=="box":
                        assert opts and opts[0]["tick"]==i
                finally:
                    env.close()
        finally:
            core.close();db.close()
    save(OUT/"replays"/path.name.replace("match-","seed-"),dict(records=[dict(seed=g["seed"],begin=i,arms=arms)]))


def execute():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    design()
    d=json.loads((OUT/"design.json").read_text());folder=Path(d["source"])
    paths=[folder/f"match-{c['seed']}.json" for c in d["selected"]]
    cache=DecisionCache(CACHE,"",(folder/"sampler-checkpoint.txt").read_text().strip())
    try:
        rows=collect(paths,"replays",cache,OUT,__file__)
    finally:
        cache.db.close()
    goals={m:[sum(r["arms"][m]["goals"][j] for r in rows) for j in (0,1)] for m in ("usual","box")}
    passed=goals["box"][0]>=goals["usual"][0] and goals["box"][1]<goals["usual"][1]
    save(OUT/"probe.json",dict(goals=goals,passed=passed))
    print("Selected goals",goals,passed,flush=True)
    if passed and run("development",("usual","box"),OUT,SEEDS,player) and run("confirmation",("usual","box"),OUT,SEEDS,player):
        from qualify_defensive_trials import qualification
        from qualify_inkling import twenty_clean_wins
        folder,medium=qualification(OUT/"confirmation/box","medium")
        save(OUT/"qualification.json",dict(path=str(folder),result=medium))
        if medium["passed"] and twenty_clean_wins(medium["scores"]):
            folder,hard=qualification(folder,"hard")
            save(OUT/"hard-qualification.json",dict(path=str(folder),result=hard))


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]))
    elif sys.argv[1]=="design":
        design()
    else:
        execute()
