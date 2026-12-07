"""Screen two pursuit reads on hard and medium, then confirm a winner on distinct seeds."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compare_box_edge_levels import eligible
from diagnose_frozen_difficulty import MEDIUM as SOURCE, CACHE
from dribble_pursuit import SYSTEM,briefing
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from player_context import messages_at
from qualify_inkling import SCENARIOS,file_hash
from sampling_protocol import MENU_SUFFIX

OUT=ROOT/"runs/hard-development/dribble-pursuit"
SEEDS={"development":{"hard":list(range(15145,15165)),"medium":list(range(15145,15155))},
       "confirmation":{"hard":list(range(15165,15205)),"medium":list(range(15165,15185))}}
SYSTEM+=MENU_SUFFIX

def choices(g,cache,feature,read):
    counts=Counter()
    if feature not in g["features"]:
        return counts
    old=g["features"].copy()
    old.pop(feature)
    base=dict(g,features=old)
    for i,r in enumerate(g["decisions"]):
        cue=read(g,i)
        if cue is None:
            continue
        _,usual,keys=cue
        assert r["reply"] in keys
        counts["cues"]+=1
        counts["steered"]+=r["reply"]!=usual
        system,observation=messages_at(base,i)
        prior=cache.choose(observation["content"],system["content"])
        counts["usual_reply_verified"]+=1
        counts["changed"]+=r["reply"]!=prior
    return counts


def play(folder,level,mode,seeds,feature,read,system,extra=None,source=SOURCE):
    folder.mkdir(parents=True,exist_ok=True)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        dest=folder/name
        if dest.exists():
            assert file_hash(dest)==file_hash(source/name)
        else:
            shutil.copyfile(source/name,dest)
    fs=json.loads((source/"features.json").read_text())
    if mode!="usual":
        fs[feature]=dict(mode=mode,system=system,**(extra or {}))
    if (folder/"features.json").exists():
        assert json.loads((folder/"features.json").read_text())==fs
    else:
        save(folder/"features.json",fs)
    cmd=[str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(folder),"--view","12","--interval","1",
         "--cache",str(CACHE),"--checkpoint",str(folder/"sampler-checkpoint.txt"),"--difficulty",level,
         "--diagnostic","--seeds",*map(str,seeds)]
    with (folder/"evaluation.log").open("a") as log:
        subprocess.run(cmd,stdout=log,stderr=log,cwd=ROOT,check=True)
    settings=json.loads((folder/"settings.json").read_text())
    assert settings["scenario"]==SCENARIOS[level]
    checkpoint=(folder/"sampler-checkpoint.txt").read_text().strip()
    scores=[]; passes=Counter(); decisions=Counter()
    cache=DecisionCache(CACHE,"",checkpoint) if feature in fs else None
    try:
        for seed in seeds:
            g=load_match(folder/f"match-{seed}.json")
            assert g["finished"] and g["seed"]==seed and g["frames"]==len(g["decisions"])==3001
            scores.append(g["score"])
            passes.update(passing_stats(g))
            decisions.update(choices(g,cache,feature,read))
    finally:
        if cache is not None:
            cache.db.close()
    assert decisions["usual_reply_verified"]==decisions["cues"]
    result=dict(scores=scores,**score_totals(scores),passing=passes,choices=decisions)
    save(folder/"summary.json",result)
    return result


def compare(stage,out,seeds,arms,feature,read,system=SYSTEM,source=SOURCE,extra=None):
    out.mkdir(exist_ok=True,parents=True)
    design=dict(seeds=seeds,player_files={k:file_hash(source/k) for k in ("features.json","sampler-checkpoint.txt","tactics.txt")},
                system=system,arms=arms,
                criterion="On hard require a verified decision change, wins and clean wins at least level with baseline, goals against at most baseline, and at least 90% of the goals scored. Require improvement in clean wins, goals conceded or goals scored. On medium allow one fewer win and clean win, one extra concession and at least 85% of goals scored. Repeat on fresh confirmation seeds before promotion.")
    if extra is not None:design["parameters"]=extra
    if (out/"design.json").exists():
        assert json.loads((out/"design.json").read_text())==design
    else:
        save(out/"design.json",design)
    if stage=="design":return
    modes=list(arms) if stage=="development" else ["usual",json.loads((out/"development.json").read_text())["selected"]]
    assert all(modes)
    results={k:{} for k in modes}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(play,out/stage/level/mode,level,mode,seeds[stage][level],feature,read,system,extra,source):(level,mode)
              for level in ("hard","medium") for mode in modes}
        for job in as_completed(jobs):
            level,mode=jobs[job];result=job.result();results[mode][level]=result
            print(stage,level,mode,{k:result[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")},flush=True)
    good=[m for m in modes[1:] if eligible(results[m],results["usual"])]
    winner=max(good,key=lambda m:(results[m]["hard"]["clean_wins"],-results[m]["hard"]["goals_against"],results[m]["hard"]["goals_for"])) if good else None
    save(out/(stage+".json"),dict(results=results,selected=winner))
    print("selected",winner,flush=True)

if __name__=="__main__":
    compare(sys.argv[1],OUT,SEEDS,{"usual":"Current passing policy","meet":"Steer to the dribbler's projected path",
            "block":"Steer toward the less-covered side of the shot lane ahead of the dribbler"},"dribble_pursuit",briefing)
