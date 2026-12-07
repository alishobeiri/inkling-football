"""Supervise unranked passing choices with their paired native outcomes and measure actual hosted decisions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from probe_pass_length import OUT,SYSTEM
from test_clearance_heading import CACHE,SOURCE
from train_wing_choices import START,fit
from qualify_defensive_trials import qualification,twenty_clean_wins

DEST=OUT/"adapter"


def read(split):
    deadline=time.monotonic()+7200
    while not (OUT/f"{split}.json").exists():
        if time.monotonic()>deadline:raise TimeoutError(split)
        time.sleep(3)
    return [dict(seed=j["seed"],**c) for p in sorted((OUT/split).glob("seed-*.json"))
            for j in [json.loads(p.read_text())] for c in j["cases"]]


def target(case):
    regular=case["facts"]["usual"]
    p,l=case["outcomes"]["p"],case["outcomes"][regular]
    for field,direction in (("ga",-1),("gf",1),("receipt",1),("opponent_deep",-1),("progressive",1)):
        x,y=p[field],l[field]
        if field=="receipt":x,y=(x=="teammate"),(y=="teammate")
        if x!=y:return ("p" if direction*(int(x)-int(y))>0 else regular),field
    return None,None


def corpus(cases):
    rng=random.Random(71815);examples=[];matches=set();kinds=Counter();choices=Counter()
    def datum(system,txt,k):
        return [dict(role="system",content=system),dict(role="user",content=txt),dict(role="assistant",content=k)]
    for c in cases:
        k,signal=target(c)
        if k is None:continue
        matches.add(c["seed"]);kinds[signal]+=1;choices["short" if k=="p" else "usual"]+=1
        for key in ("normal","reverse"):
            repetitions=3 if signal in ("gf","ga") else 1
            examples.extend([datum(SYSTEM,c[key],k)]*repetitions)
    rng.shuffle(examples);examples=examples[:480]
    pairs=len(examples)
    ledger=json.loads((START.parent/"phase-context-search/ranked-responses.json").read_text())
    for txt,k in rng.sample(sorted(ledger["keys"].items()),pairs):examples.append(datum(ledger["system"],txt,k))
    save(DEST/"training-data.json",dict(cases=len(cases),decisive_matches=len(matches),reasons=kinds,
                                       choices=choices,passing_examples=pairs,rehearsal=pairs))
    return examples,len(matches)>=24 and all(choices[k]>=16 for k in ("short","usual"))


def assess(cases,checkpoint,system=SYSTEM):
    cache=DecisionCache(CACHE,system,checkpoint);queries=sorted({c[key] for c in cases for key in ("normal","reverse")})
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:response=dict(zip(queries,pool.map(cache.choose,queries)))
    finally:cache.db.close()
    result=Counter()
    for c in cases:
        k,reverse=[response[c[n]] for n in ("normal","reverse")];base=c["outcomes"][c["facts"]["usual"]]
        result.update(windows=1,same_order=int(k==reverse),short=int(k=="p"),usual_completed=int(base["receipt"]=="teammate"),
                      usual_ga=base["ga"],usual_gf=base["gf"])
        if k not in c["outcomes"] or reverse not in c["outcomes"]:result["outside_menu"]+=1
        if k not in c["outcomes"]:continue
        r=c["outcomes"][k];result.update(completed=int(r["receipt"]=="teammate"),ga=r["ga"],gf=r["gf"])
    return dict(result)


def full(name,checkpoint,seeds,system=SYSTEM,parent=DEST):
    folder=parent/"matches"/name;folder.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(SOURCE/"tactics.txt",folder/"tactics.txt")
    features=json.loads((SOURCE/"features.json").read_text())
    if name!="usual":features["pass_length"]=dict(system=system)
    save(folder/"features.json",features);(folder/"sampler-checkpoint.txt").write_text(checkpoint+"\n")
    subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12","--interval","1",
        "--checkpoint",str(folder/"sampler-checkpoint.txt"),"--cache",str(CACHE),"--difficulty","medium","--seeds",*map(str,seeds)],check=True,cwd=ROOT)
    scores=[];tally=Counter()
    for s in seeds:
        g=load_match(folder/f"match-{s}.json");assert g["frames"]==len(g["decisions"])==3001 and g["finished"]
        scores.append(g["score"]);tally.update(passing_stats(g))
    return dict(**score_totals(scores),scores=scores,passing=tally)


def main():
    DEST.mkdir(exist_ok=True)
    seeds=list(range(9573,9613))
    save(DEST/"design.json",dict(full_match_seeds=seeds,
        teacher="Between two branches from an identical native state, prefer fewer conceded, then more scored, then a completed receipt by a different teammate, then avoiding deep opponent possession, then progressive receipt. Drop ties. Supervise both menu orders, give goal differences triple weight, cap passing examples at 480 with the same number of ordinary decisions, and train two epochs.",
        assessment="On each of two disjoint splits require every response in the evaluated menu, at least three more completed passes than the usual branches, goals conceded at most usual, goals scored at least usual minus one, and equal or improved order stability versus the original checkpoint. Require held-out full match clean wins and passing to improve against both controls without increasing concessions before fresh qualification."))
    values,ready=corpus(read("train"))
    if not ready:save(DEST/"decision.json",dict(trained=False,reason="Insufficient two-sided native passing outcomes"));return
    if not (DEST/"sampler-checkpoint.txt").exists():fit(values,DEST,"unranked-pass-length")
    previous=(SOURCE/"sampler-checkpoint.txt").read_text().strip();new=(DEST/"sampler-checkpoint.txt").read_text().strip()
    for split in ("tune","test"):
        rows=read(split);orig=assess(rows,previous);after=assess(rows,new)
        passed=(not after.get("outside_menu") and after["completed"]>=after["usual_completed"]+3 and
            after["ga"]<=after["usual_ga"] and after["gf"]>=after["usual_gf"]-1 and after["same_order"]>=orig["same_order"])
        save(DEST/f"{split}.json",dict(previous=orig,trained=after,advance=passed));print(split,after,passed,flush=True)
        if not passed:save(DEST/"decision.json",dict(trained=True,stopped=split));return
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(full,k,cp,seeds) for k,cp in (("usual",previous),("prompt",previous),("trained",new))}
        results={k:j.result() for k,j in jobs.items()}
    save(DEST/"matches.json",results);r=results["trained"]
    advance=all(r["clean_wins"]>c["clean_wins"] and r["goals_against"]<=c["goals_against"] and
            r["wins"]>=c["wins"]-1 and r["goals_for"]>=.85*c["goals_for"] and r["passing"]["completed"]>c["passing"]["completed"]
            for c in (results["usual"],results["prompt"]))
    save(DEST/"decision.json",dict(trained=True,advance_to_qualification=advance))
    if advance:
        source=DEST/"matches/trained"
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::17]],
                        "--cache",str(CACHE)],cwd=ROOT,check=True)
        medium,m=qualification(source,"medium")
        if m["passed"] and twenty_clean_wins(m["scores"]):qualification(medium,"hard")


if __name__=="__main__":main()
