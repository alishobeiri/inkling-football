"""Qualify a confirmed intervention once, then apply the existing medium-to-hard gate."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from match_store import save
from qualify_inkling import LADDER,start,run,twenty_clean_wins

RISK=ROOT/"runs/tinker-imitation/concession-risk";CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"
BASE=RISK/"danger-interventions"
GROUPS=("clearance-heading","goalbound-reception","rebound-touch","lead-outlet","danger-interventions")


def read(path):
    while not path.exists():time.sleep(4)
    return json.loads(path.read_text())


def rank(r):
    return r["clean_wins"],-r["goals_against"],r["goals_for"],r["wins"]


def eligible(a,b,passing=False):
    if passing:
        return a["clean_wins"]>b["clean_wins"] and a["wins"]>=b["wins"] and a["goals_against"]<=b["goals_against"]
    return rank(a)>rank(b) and a["goals_against"]<=b["goals_against"] and a["wins"]>=b["wins"]-1


def confirmed(name):
    p=RISK/name
    if name=="danger-interventions":
        if not read(p/"held-out.json")["advance_to_full_matches"]:return None
        r=read(p/"full-results.json");key="outcome";source=p/"full-matches"/key
    else:
        dev=read(p/"development.json");key=max((k for k in dev if k!="usual"),key=lambda k:rank(dev[k]))
        if not eligible(dev[key],dev["usual"],name=="lead-outlet"):return None
        r=read(p/"confirmation.json");source=p/"confirmation"/key
    a,b=r[key],r["usual"]
    if len(a["scores"])!=40 or len(b["scores"])!=40:raise ValueError("Incomplete confirmation fixtures")
    if not eligible(a,b,name=="lead-outlet") or a["clean_wins"]<=b["clean_wins"]:return None
    return dict(name=name,source=str(source),tested=a,baseline=b)


def qualification(source,difficulty):
    previous=[p.parent for p in (LADDER/difficulty).glob("*/frozen.json")
              if json.loads(p.read_text())["source"]==str(source.resolve())]
    folder=max(previous) if previous else start(source,difficulty)
    if not (folder/"result.json").is_file():run(folder,CACHE)
    return folder,json.loads((folder/"result.json").read_text())


if __name__=="__main__":
    save(BASE/"promotion-design.json",dict(candidates=GROUPS,rule="Require a clean-win gain on a separate forty-match full comparison, no additional conceded goals, and at most one lost win. Passing variant may not lose any wins. Choose the highest confirmation clean-win count, then fewer conceded, then more scored. Freeze once and run 20 unused medium seeds; require verified 20 clean wins before using hard."))
    candidates=[v for n in GROUPS if (v:=confirmed(n)) is not None]
    save(BASE/"confirmed-candidates.json",candidates)
    if not candidates:
        print("No independently confirmed candidate.",flush=True);sys.exit()
    chosen=max(candidates,key=lambda c:rank(c["tested"]))
    source=Path(chosen["source"])
    sample=sorted(source.glob("match-*.json"))[::13]
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*map(str,sample),"--cache",str(CACHE)],check=True,cwd=ROOT)
    medium,m=qualification(source,"medium")
    print("Medium qualification",medium,m["wins"],m["clean_wins"],flush=True)
    if m["passed"] and twenty_clean_wins(m["scores"]):
        hard,h=qualification(medium,"hard")
        print("Hard qualification",hard,h["wins"],h["clean_wins"],flush=True)
    subprocess.run(["/Users/alishobeiri/anaconda3/bin/python","plot_win_rate.py",str(LADDER),
                    str(ROOT/"runs/charts/fresh-medium-progress.png"),"--fresh-tests-only"],cwd=ROOT,check=True)
