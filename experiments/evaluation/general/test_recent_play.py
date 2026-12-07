"""Evaluate frozen rankings against the same hosted player on full medium matches."""
from concurrent.futures import ProcessPoolExecutor
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from match_analysis import score_totals
from player_context import messages_at
from test_concession_briefings import briefing,simulate
from train_recent_play import OUT as RECENT
from test_action_availability import OUT as AVAIL
from qualify_defensive_trials import CACHE,qualification,twenty_clean_wins

SOURCE=RECENT.parent/"frozen"
RECIPES={"current-half":("current","all",.5),"recent-half":("sequence","all",.5),
         "recent-full":("sequence","all",1.),"defense-half":("sequence","defense",.5),
         "defense-full":("sequence","defense",1.),"attack-half":("sequence","attack",.5),
         "attack-full":("sequence","attack",1.)}


def config(kind,variant):
    game,answers=briefing("players-top20")
    if variant=="usual":return game,answers
    if kind=="effective":
        from test_effective_play import recipe
        game["features"]["effective_play"]=recipe(variant)
        return game,answers
    if kind=="availability":game["features"]["action_availability"]=variant
    else:
        name,scope,weight=RECIPES[variant];model=json.loads((RECENT/f"{name}.json").read_text())
        game["features"]["recent_play"]={k:model[k] for k in ("path","sha256","history")}
        game["features"]["recent_play"].update(scope=scope,weight=weight)
    return game,answers


def play(job):
    kind,root,stage,seed,variant=job
    path=root/stage/variant/f"seed-{seed}.json"
    if path.exists():return json.loads(path.read_text())["score"]
    game,answers=config(kind,variant)
    score=simulate(seed,game,answers,messages_at,history_steps=7)
    save(path,dict(seed=seed,score=score,frames=3001))
    return score


def evaluate(kind,root,stage,seeds,variants):
    for v in variants:(root/stage/v).mkdir(exist_ok=True,parents=True)
    jobs=[(kind,root,stage,s,v) for s in seeds for v in variants]
    with ProcessPoolExecutor(max_workers=3) as pool:played=list(pool.map(play,jobs))
    result={}
    for v in variants:
        scores=[s for j,s in zip(jobs,played) if j[-1]==v]
        result[v]=dict(**score_totals(scores),scores=scores)
    save(root/f"{stage}.json",result)
    print(stage,{v:quality(s) for v,s in result.items()},flush=True)
    return result


def quality(s):
    return s["clean_wins"],-s["goals_against"],s["wins"],s["goals_for"]


def better(s,ordinary):
    return (s["clean_wins"]>ordinary["clean_wins"] and s["goals_against"]<=ordinary["goals_against"]
            and s["wins"]>=ordinary["wins"]-1 and s["goals_for"]>=.85*ordinary["goals_for"])


def freeze(kind,root,variant):
    folder=root/"frozen"/variant;folder.mkdir(exist_ok=True,parents=True)
    game,_=config(kind,variant)
    for name in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(SOURCE/name,folder/name)
    save(folder/"features.json",game["features"])
    return folder


def verify(kind,root,variant,seeds,stage):
    folder=freeze(kind,root,variant)
    subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
        "--view","12","--interval","1","--difficulty","medium","--checkpoint",str(folder/"sampler-checkpoint.txt"),
        "--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    matches=[]
    for seed in seeds:
        p=folder/f"match-{seed}.json";g=load_match(p)
        assert g["finished"] and g["frames"]==len(g["decisions"])==3001
        assert g["score"]==json.loads((root/stage/variant/f"seed-{seed}.json").read_text())["score"]
        matches.append(p)
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*map(str,matches),
                    "--cache",str(CACHE)],cwd=ROOT,check=True)
    return folder


def wait_for(path):
    deadline=time.monotonic()+3600
    while not path.exists():
        if time.monotonic()>deadline:raise TimeoutError(path)
        time.sleep(2)
    return json.loads(path.read_text())


def qualify(source):
    medium,record=qualification(source,"medium")
    if record["passed"] and twenty_clean_wins(record["scores"]):qualification(medium,"hard")


def test_recent():
    wait_for(RECENT/"native-input-check.json");wait_for(RECENT/"held-out.json")
    stages={"screen":list(range(9001,9017)),"semifinal":list(range(9017,9049)),"confirmation":list(range(9049,9109))}
    signatures={k:json.loads((RECENT/f"{k}.json").read_text())["sha256"] for k in ("current","sequence")}
    save(RECENT/"match-design.json",dict(seeds=stages,candidates=RECIPES,weights_sha256=signatures,
        code_sha256=sha256((ROOT/"recent_play.py").read_bytes()).hexdigest(),
        rule="Screen all on 16 paired medium seeds. Best two retaining at least 85% of goals and within one baseline win go to 32 seeds. Best with more clean wins and no extra conceded goes to 60 seeds. Verify three traces and qualify only on a repeated improvement."))
    variants=["usual",*RECIPES]
    for stage,seeds in stages.items():
        result=evaluate("recent",RECENT,stage,seeds,variants);base=result["usual"]
        filtered=[v for v in variants if v!="usual" and result[v]["wins"]>=base["wins"]-1 and result[v]["goals_for"]>=.85*base["goals_for"]]
        if stage!="screen":filtered=[v for v in filtered if better(result[v],base)]
        if not filtered:
            save(RECENT/"decision.json",dict(stopped=stage));return
        finalists=sorted(filtered,key=lambda v:quality(result[v]),reverse=True)[:2 if stage=="screen" else 1]
        variants=["usual",*finalists]
    qualify(verify("recent",RECENT,finalists[0],seeds[::23],"confirmation"))


def test_availability():
    seeds=list(range(9151,9191))
    save(AVAIL/"follow-up-design.json",dict(seeds=seeds,
         rule="Verify three full traces from the first independent 20 even if the experiment loses. Require improved clean wins, no extra conceded, within one baseline win and 85% of scored goals to run 40 further medium matches. If improvement repeats, run new frozen medium qualification."))
    result=wait_for(AVAIL/"confirmation.json");name=next(k for k in result if k!="usual")
    verify("availability",AVAIL,name,[9111,9120,9130],"confirmation")
    if better(result[name],result["usual"]):
        again=evaluate("availability",AVAIL,"replication",seeds,["usual",name])
        if better(again[name],again["usual"]):
            qualify(verify("availability",AVAIL,name,seeds[::17],"replication"))
            return
        stopped="replication"
    else:stopped="confirmation"
    save(AVAIL/"decision.json",dict(stopped=stopped,variant=name,promoted=False))


def test_duplicate():
    root=AVAIL/"duplicate-only";root.mkdir(exist_ok=True)
    stages={"evaluation":list(range(9131,9151)),"replication":list(range(9191,9231))}
    save(root/"design.json",dict(seeds=stages,variant="duplicate_only",
        method="Keep the preferred legal button and its original name. Replace only duplicate continuations in the two offered buttons. Compare with the frozen actor. Advance only with more clean wins, no extra conceded, no more than one lost win and at least 85% of ordinary goals scored."))
    for stage,seeds in stages.items():
        r=evaluate("availability",root,stage,seeds,["usual","duplicate_only"])
        if not better(r["duplicate_only"],r["usual"]):
            save(root/"decision.json",dict(stopped=stage,promoted=False));return
    qualify(verify("availability",root,"duplicate_only",seeds[::17],"replication"))


def confirm_engine_mask():
    seeds=list(range(9231,9271))
    save(AVAIL/"engine-replication-design.json",dict(seeds=seeds,
        reason="A diagnostic retest of the rules-only filter gained one clean win on the same twenty comparison fixtures. Confirm independently before promotion. Require more clean wins, no extra conceded, within one win and at least 85% of goals for."))
    observed=wait_for(AVAIL/"engine-only.json")
    control=wait_for(AVAIL/"confirmation.json")
    verify("availability",AVAIL,"engine",[9111,9120,9130],"engine-only")
    if not better(observed["engine"],control["usual"]):return
    results=evaluate("availability",AVAIL,"engine-replication",seeds,["usual","engine"])
    advance=better(results["engine"],results["usual"])
    save(AVAIL/"engine-decision.json",dict(advance_to_qualification=advance))
    if advance:qualify(verify("availability",AVAIL,"engine",seeds[::17],"engine-replication"))


if __name__=="__main__":
    if "--availability" in sys.argv:test_availability()
    elif "--engine-only" in sys.argv:confirm_engine_mask()
    elif "--duplicate-only" in sys.argv:test_duplicate()
    else:test_recent()
