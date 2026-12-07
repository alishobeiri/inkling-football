"""Try one early turn only where independently repeated 15-second branches improve football outcomes."""
import json
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from test_turnover_steps import OUT,ROOT,CACHE,matches,save,qualification,twenty_clean_wins

BRANCH=OUT/"single-button-outcomes"
DEST=BRANCH/"full-matches"
SEEDS=list(range(10221,10261))


def read(name):
    while not (BRANCH/f"{name}.json").exists():time.sleep(3)
    return json.loads((BRANCH/f"{name}.json").read_text())


def qualifies(group):
    a,b=group["turn"],group["usual"]
    return (a["cases"]>=20 and a["ga"]<=b["ga"] and a["gf"]>=b["gf"] and a["box"]<=b["box"]+1
            and (a["ga"]<b["ga"] or a["gf"]>=b["gf"]+2 or (a["regains_2s"]>=b["regains_2s"]+2 and a["box"]<b["box"])))


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    save(DEST/"design.json",dict(seeds=SEEDS,selection="Pick at most one type of single early turn supported on 80 training matches. Require at least 20 windows, no more concessions, at least as many goals scored and at most one extra opponent box entry. Require fewer concessions, at least two more goals scored, or at least two more early regains plus fewer box entries. Require the same rule on the separate 40-match branch set. Then compare 40 complete unused medium fixtures with Inkling choosing at most once per opportunity."))
    train=read("train");valid=[k for k,v in train.items() if qualifies(v)]
    if not valid:
        save(DEST/"decision.json",dict(stopped="training branches"));return
    def key(k):
        a,b=train[k]["turn"],train[k]["usual"]
        return (b["ga"]-a["ga"],a["gf"]-b["gf"],b["box"]-a["box"],a["regains_2s"]-b["regains_2s"])
    best=max(valid,key=key);test=read("test")
    if not qualifies(test[best]):
        save(DEST/"decision.json",dict(stopped="reserved branches",selected=best));return
    name="first-"+best
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(matches,"matches",k,SEEDS,DEST) for k in ("usual",name)}
        result={k:j.result() for k,j in jobs.items()}
    save(DEST/"full.json",result)
    a,b=result[name],result["usual"]
    advance=(a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"]
             and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"])
             and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"] and not a["buttons"].get("outside_menu"))
    save(DEST/"decision.json",dict(selected=best,advance_to_qualification=advance))
    if advance:
        source=DEST/"matches"/name
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in SEEDS[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
        m,r=qualification(source,"medium")
        if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")


if __name__=="__main__":main()
