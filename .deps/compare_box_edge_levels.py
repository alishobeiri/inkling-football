"""Develop the edge-of-box prompt primarily on hard, with a matched medium regression set."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from box_edge_choice import briefing
from diagnose_frozen_difficulty import MEDIUM as SOURCE,CACHE
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from qualify_inkling import SCENARIOS,file_hash
from sampling_protocol import MENU_SUFFIX

OUT=ROOT/"runs/hard-development/box-edge"
SYSTEM=("You control @ and attack right. At the edge of the box, judge whether the best chance is available "
        "now. Shoot through a clear lane before it closes. When blocked, use a touch or an open onside "
        "teammate to find a better angle. Choose one listed button."+MENU_SUFFIX)
LEVELS=("hard","medium")
SEEDS={"development":{"hard":list(range(15075,15095)),"medium":list(range(15075,15085))},
       "confirmation":{"hard":list(range(15095,15135)),"medium":list(range(15095,15115))}}


def play(stage,level,arm):
    seeds=SEEDS[stage][level]
    folder=OUT/stage/level/arm
    folder.mkdir(exist_ok=True,parents=True)
    for f in ("tactics.txt","sampler-checkpoint.txt"):
        dest=folder/f
        if dest.exists():
            assert file_hash(dest)==file_hash(SOURCE/f)
        else:shutil.copyfile(SOURCE/f,dest)
    fs=json.loads((SOURCE/"features.json").read_text())
    if arm!="usual":fs["box_edge_choice"]=dict(mode=arm,system=SYSTEM)
    if (folder/"features.json").exists():
        assert json.loads((folder/"features.json").read_text())==fs
    else:save(folder/"features.json",fs)
    cmd=[str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(folder),"--view","12","--interval","1",
         "--cache",str(CACHE),"--checkpoint",str(folder/"sampler-checkpoint.txt"),"--difficulty",level,
         "--diagnostic","--seeds",*map(str,seeds)]
    with (folder/"evaluation.log").open("a") as stream:
        subprocess.run(cmd,stdout=stream,stderr=stream,check=True,cwd=ROOT)
    scores=[];counts=Counter();passes=Counter()
    assert json.loads((folder/"settings.json").read_text())["scenario"]==SCENARIOS[level]
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json")
        assert g["finished"] and g["seed"]==seed and len(g["decisions"])==g["frames"]==3001
        scores.append(g["score"]);passes.update(passing_stats(g))
        if arm=="usual":continue
        for i,r in enumerate(g["decisions"]):
            b=briefing(g,i)
            if b:
                msg,usual,keys=b
                assert r["reply"] in keys
                counts.update(cues=1,changed=int(r["reply"]!=usual),shot=int(r["reply"]=="s"),passed=int(r["reply"]=="p"))
    result=dict(scores=scores,**score_totals(scores),passing=passes,choices=counts)
    save(folder/"summary.json",result)
    return result


def eligible(a,b):
    h,m=a["hard"],a["medium"]
    u,v=b["hard"],b["medium"]
    return (h["choices"]["changed"]>0 and h["wins"]>=u["wins"] and h["clean_wins"]>=u["clean_wins"]
            and h["goals_against"]<=u["goals_against"] and h["goals_for"]>=.9*u["goals_for"]
            and (h["clean_wins"]>u["clean_wins"] or h["goals_against"]<u["goals_against"] or h["goals_for"]>u["goals_for"])
            and m["wins"]>=v["wins"]-1 and m["clean_wins"]>=v["clean_wins"]-1
            and m["goals_against"]<=v["goals_against"]+1 and m["goals_for"]>=.85*v["goals_for"])


def main(stage):
    OUT.mkdir(exist_ok=True,parents=True)
    if stage=="design":
        design=dict(source=str(SOURCE),seed_groups=SEEDS,system=SYSTEM,
            arms=dict(usual="Frozen incumbent",early="Offer shooting while a clear lane is closing or the defender is close.",
                      patient="When the usual shot is obstructed, offer a carry or an onside short outlet if one is open."),
            gate="Advance on hard with no worse wins, clean wins or goals against, retaining 90% of scoring, and an improvement in clean wins, conceded or scored. The smaller matched medium group may lose at most one win and one clean win, concede one extra and retain 85% of scoring. Repeat on 40 hard and 20 medium, using fresh seeds. Select by hard clean wins, fewer concessions, then scoring.")
        if (OUT/"design.json").exists():assert json.loads((OUT/"design.json").read_text())==design
        else:save(OUT/"design.json",design)
        return
    arms=["usual","early","patient"] if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(arms)
    res={k:{} for k in arms}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(play,stage,level,arm):(arm,level) for level in LEVELS for arm in arms}
        for fut in as_completed(jobs):
            arm,level=jobs[fut];r=fut.result();res[arm][level]=r
            print(stage,level,arm,{k:r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")},flush=True)
    passed=[m for m in arms[1:] if eligible(res[m],res["usual"])]
    selected=max(passed,key=lambda m:(res[m]["hard"]["clean_wins"],-res[m]["hard"]["goals_against"],res[m]["hard"]["goals_for"])) if passed else None
    save(OUT/(stage+".json"),dict(results=res,selected=selected))
    print("selected",selected,flush=True)


if __name__=="__main__":main(sys.argv[1])
