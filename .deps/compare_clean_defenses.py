"""Compare frozen policies on the same full medium fixtures and verify defensive handoffs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys

from compare_dribble_pursuit import ROOT, play
from compare_hard_archives import first_changes
from handoff_press_read import SYSTEM, opening
from match_store import load_match, save
from qualify_inkling import file_hash
from switch_followup import transferred

OUT = ROOT / "runs/hard-development/offside-aware-defending"
ARCHIVE = ROOT / "runs/staged-reliability/medium"
CURRENT = ARCHIVE / "20261203T082442353692Z"
EARLIER = ARCHIVE / "20261202T163421775841Z"
PRIOR = ROOT / "runs/hard-development/offside-attempt-risk/possible-receivers/kick-angle/forward-support-matches/confirmation"
SEEDS = {"development": list(range(16785,16805)), "confirmation": list(range(16905,16925))}
NAMES = ("usual","earlier","combined","read")
METRICS = ("wins","clean_wins","goals_for","goals_against")

def frozen_json(path, value):
    if path.exists():
        assert json.loads(path.read_text()) == value
    else:
        save(path,value)

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    files = ("tactics.txt","sampler-checkpoint.txt","features.json")
    sources = {"usual":CURRENT, "earlier":EARLIER}
    current = json.loads((CURRENT/"features.json").read_text())
    old = json.loads((EARLIER/"features.json").read_text())
    assert old.pop("switch_followup") == "pressure"
    assert all(current[k]==v for k,v in old.items())
    assert set(current)-set(old)=={"backward_loft","outlet_windup","circulation","possession_followup","onside_passing","pass_review"}
    for f in files:
        assert file_hash(CURRENT/f)==file_hash(PRIOR/"medium/usual"/f)
        if f != "features.json":
            assert file_hash(CURRENT/f)==file_hash(EARLIER/f)
    for name, additions in {"combined":{"switch_followup":"pressure"},
                            "read":{"switch_followup":"switch_only","handoff_press_read":{"system":SYSTEM}}}.items():
        d = OUT/"players"/name
        d.mkdir(parents=True,exist_ok=True)
        frozen_json(d/"features.json",{**current,**additions})
        for f in files[:2]:
            if not (d/f).exists():
                shutil.copyfile(CURRENT/f,d/f)
            assert file_hash(CURRENT/f)==file_hash(d/f)
        sources[name]=d
    frozen_json(OUT/"design.json",dict(seeds=SEEDS, profiles={k:file_hash(p/"features.json") for k,p in sources.items()},
        selection="Compare complete paired medium games. No fewer wins or clean wins, no more conceded, at least 90% of incumbent goals for, and strictly better clean wins or goals against. Rank eligible policies by clean wins, fewest conceded, wins, goals scored, then preference for keeping the incumbent passing instructions. Repeat on new paired confirmation fixtures before official qualification.",
        arms={"earlier":"older 16-clean-win archived player","combined":"current passing plus older mandatory one-tick press after a successful manual switch",
              "read":"current passing plus a choice between a single press and inside cover when control transfers near their carrier"}))
    base=OUT/"development/medium"
    base.mkdir(parents=True,exist_ok=True)
    if not (base/"usual").exists():
        (base/"usual").symlink_to(PRIOR/"medium/usual",target_is_directory=True)
    assert (base/"usual").resolve()==(PRIOR/"medium/usual").resolve()
    return sources

def eligible(c,b):
    return (c["wins"]>=b["wins"] and c["clean_wins"]>=b["clean_wins"] and c["goals_against"]<=b["goals_against"]
            and 10*c["goals_for"]>=9*b["goals_for"]
            and (c["clean_wins"]>b["clean_wins"] or c["goals_against"]<b["goals_against"]))

def run(stage):
    profiles = prepare()
    if stage=="design":
        return
    modes = NAMES if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(modes)
    folder=OUT/stage/"medium"
    seeds=SEEDS[stage]
    results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={}
        for m in modes:
            d=folder/m
            if stage=="development" and m=="usual":
                results[m]=json.loads((d/"summary.json").read_text())
                assert sorted(int(p.stem.split("-")[1]) for p in d.glob("match-*.json"))==seeds
            else:
                jobs[pool.submit(play,d,"medium","usual",seeds,"frozen_comparison",None,None,None,profiles[m])]=m
        for job in as_completed(jobs):
            m=jobs[job]
            results[m]=job.result()
            print(stage,m,[results[m][k] for k in METRICS],flush=True)
    changes={}
    for m in modes[1:]:
        diffs=first_changes(folder/"usual",folder/m,seeds)
        assert diffs
        if m in ("combined","read"):
            for d in diffs:
                g=load_match(folder/m/f"match-{d['seed']}.json")
                i=d["tick"]
                if m=="combined":
                    assert transferred(g["decisions"],i) and d["after"]=="c"
                else:
                    assert opening(g["decisions"],i)
        changes[m]=diffs
    candidates=[m for m in modes[1:] if eligible(results[m],results["usual"])]
    winner=max(candidates,key=lambda m:(results[m]["clean_wins"],-results[m]["goals_against"],results[m]["wins"],
                                          results[m]["goals_for"],m!="earlier"),default=None)
    save(OUT/(stage+".json"),dict(results=results,selected=winner,first_changes=changes))
    print("selected",winner,flush=True)

if __name__=="__main__":
    run(sys.argv[1])
