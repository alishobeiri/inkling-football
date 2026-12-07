"""Prospective matched-state and full-medium tests of a marked player's first touch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import shutil
import sqlite3
import subprocess
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT, play
from compare_hard_archives import first_changes
from compare_numeric_pass_roles import qualifies
from compare_pass_roles_in_matches import BASE
from compare_pending_pass_matches import verify_one
from compare_two_release_routes import OUT as PARENT
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from regain_first_heading import arriving, cue, exits
from replay_outlet_afterstates import files
from sampling_protocol import MENU_SUFFIX, policy_id
from short_pass_projection import UNIT

OUT=PARENT/"trapped-regains"/"prospective"
SEEDS={"development":list(range(17645,17665)), "confirmation":list(range(17665,17685))}
MODES=("usual","space","outlet")
SYSTEM=("You control @. Our goal is on the left. Before taking a marked first touch, consider where "
        "the ball will be, which way the defender is moving, and whether the turn leaves an outlet. "
        "Choose one displayed movement button."+MENU_SUFFIX)


def design():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,probe_seeds=[p.stem for p in files("fresh")],method=
        "Freeze the prompt and the two heading rules before reading outcomes. For the mechanistic test sample one eligible contact spell uniformly in each of 40 separate archived medium matches, using only observations and the incumbent button through the sampled frame. Last possession was the opposition's, the ball is within five metres and a marker within 2.5 m. Compare the recorded policy with steering for at most half a second into projected space or toward a ground outlet, then resume the same hosted player. The intervention never forces a pass. Track early possession and all goals through 30 seconds. In three full-match arms Inkling chooses every button using the incumbent or an optional cue. Choose a candidate only if it improves clean wins or concessions, with no fewer wins or clean wins, no additional goals conceded, and at least 90% of incumbent scoring. Repeat on twenty unused medium seeds, then official medium qualification. Hard requires a verified 20/20 clean medium wins."))


def sample(game):
    matches=[]
    last=-30;rows=game["decisions"]
    for i,r in enumerate(rows[:-300]):
        if i-last<25 or r["reply"] not in (*UNIT,"5","r") or not arriving(rows,i):
            continue
        # Entries are states of play where both candidate directions are available.
        e=cue(rows,i,r["reply"],"space");o=cue(rows,i,r["reply"],"outlet")
        if not e or not o:continue
        last=i;matches.append((i,e[1]["alternative"],o[1]["alternative"]))
    return Random(46291+game["seed"]).choice(matches) if matches else None


def engine(path):
    from football_loop import state
    from passing_target_comparison import decide
    g=load_match(path);rs=g["decisions"];fs=g["features"];loc=sample(g)
    dest=OUT/"branches"/path.name.replace("match-","seed-")
    if not loc:
        save(dest,dict(records=[]));return
    i,escape,outlet=loc
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def lookup(system,obs):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),obs)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,obs]),flush=True)
        return json.loads(input())
    def choose(pair):return lookup(pair[0]["content"],pair[1]["content"])
    arms={}
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in rs[:i]:raw=env.step(ids[r["action"]])[0][0]
            initial=state(raw,12,fs);assert initial==rs[i]["state"]
            snap=env.get_state()
            for mode in MODES:
                env.set_state(snap);s=initial;hist=rs[:i].copy();seq=[];own=theirs=0;checks={};force=True
                heading=escape if mode=="space" else outlet
                for age in range(300):
                    j=i+age;hist.append(dict(frame=j,state=s))
                    force=force and age<5 and s["active"]==initial["active"] and s["mode"]=="normal" and s["score"]==initial["score"] and s["possession"] in ([-1,-1],[0,initial["active"]])
                    if mode=="usual":
                        assert s==rs[j]["state"];key=rs[j]["reply"]
                    elif force:key=heading
                    else:key=decide(dict(g,decisions=hist),j,choose)
                    hist[-1].update(reply=key,action=keys[key]);seq.append(key)
                    raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                    if age<20:own+=s["possession"][0]==0;theirs+=s["possession"][0]==1
                    if age in (4,19,99,299):checks[str(age+1)]=state_hash(s)
                arms[mode]=dict(goals=[s["score"][k]-initial["score"][k] for k in (0,1)],own_ticks_2s=own,
                                opposing_ticks_2s=theirs,buttons="".join(seq),checks=checks)
        finally:env.close();db.close()
    save(dest,dict(records=[dict(seed=g["seed"],tick=i,escape=escape,outlet=outlet,arms=arms)]))


def probe():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");paths=files("fresh")
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:cases=collect(paths,"branches",cache,OUT,__file__)
    finally:cache.db.close()
    totals={}
    for mode in MODES:
        arms=[r["arms"][mode] for r in cases]
        totals[mode]=dict(scored=sum(a["goals"][0] for a in arms),conceded=sum(a["goals"][1] for a in arms),
            own_ticks_2s=sum(a["own_ticks_2s"] for a in arms),opposing_ticks_2s=sum(a["opposing_ticks_2s"] for a in arms))
    report=dict(eligible_games=len(cases),games=len(paths),same_heading=sum(r["escape"]==r["outlet"] for r in cases),totals=totals)
    save(OUT/"branch-results.json",report);print(report,flush=True)


def player(mode):
    if mode=="usual":return BASE
    path=OUT/"players"/mode;path.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((BASE/"features.json").read_text())
    cfg["passing_target_comparison"].update(arrival_heading=mode,arrival_system=SYSTEM)
    frozen_json(path/"features.json",cfg)
    for n in ("tactics.txt","sampler-checkpoint.txt"):
        if not (path/n).exists():shutil.copyfile(BASE/n,path/n)
        assert (path/n).read_bytes()==(BASE/n).read_bytes()
    return path


def run(stage,modes,root=OUT,seeds=SEEDS,policy_factory=player):
    def one(m):
        p=root/stage/m
        if (p/"summary.json").exists():return json.loads((p/"summary.json").read_text())
        return play(p,"medium","usual",seeds[stage],"frozen_comparison",None,None,None,policy_factory(m))
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:scores=dict(zip(modes,pool.map(one,modes),strict=True))
    usage={};changes={}
    for m in modes[1:]:
        p=root/stage/m;counts=Counter()
        for seed in seeds[stage]:
            g=load_match(p/f"match-{seed}.json")
            for row in g["decisions"]:
                tag=row.get("target_comparison",{});phase=tag.get("arrival")
                if phase:
                    counts[phase]+=1;counts[phase+"_changed"]+=row["reply"]!=tag["original"]
        changes[m]=first_changes(root/stage/"usual",p,seeds[stage]);usage[m]=counts
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify-at",str(root),stage,*modes],check=True)
    eligible=[m for m in modes[1:] if changes[m] and qualifies(scores[m],scores["usual"])]
    best=max(eligible,key=lambda m:(scores[m]["clean_wins"],-scores[m]["goals_against"],scores[m]["goals_for"])) if eligible else None
    save(root/(stage+".json"),dict(selected=best,scores=scores,usage=usage,changes=changes))
    print(stage,{m:[s[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,s in scores.items()},best,flush=True)
    return best


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]))
    elif sys.argv[1] in ("verify","verify-at"):
        root,stage,modes=(OUT,sys.argv[2],sys.argv[3:]) if sys.argv[1]=="verify" else (Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
        seeds=json.loads((root/"design.json").read_text())["seeds"]
        for m in modes:
            with ProcessPoolExecutor(max_workers=3) as pool:rs=list(pool.map(verify_one,[root/stage/m/f"match-{s}.json" for s in seeds[stage]]))
            save(root/stage/(m+"-verified.json"),rs)
    else:
        design()
        if sys.argv[1]=="probe":probe()
        elif sys.argv[1]=="matches":
            best=run("development",MODES)
            if best and run("confirmation",("usual",best)):
                from qualify_defensive_trials import qualification
                from qualify_inkling import twenty_clean_wins
                f,m=qualification(OUT/"confirmation"/best,"medium")
                save(OUT/"qualification.json",dict(path=str(f),result=m))
                if m["passed"] and twenty_clean_wins(m["scores"]):
                    f,h=qualification(f,"hard")
                    save(OUT/"hard-qualification.json",dict(path=str(f),result=h))
