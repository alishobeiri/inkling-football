"""Test role-aware screening instructions on identical full medium fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache,SCENARIO
from match_analysis import score_totals
from match_store import load_match,save
from midfield_screen import BACK,GUIDE,MIDFIELD,briefing,shape
from player_context import system_prompt

SOURCE=ROOT/"runs/tinker-imitation/concession-risk/frozen"
OUT=SOURCE.parent/"midfield-screen"
CACHE=ROOT/"runs/reliability/v03/hosted-actions.sqlite"
MODES=("usual","midfield","midfield-and-back-line")
SEEDS=list(range(7351,7371))
CONFIRM=list(range(7371,7411))


def configure(folder,mode):
    folder.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":
        back=mode=="midfield-and-back-line"
        prompt=system_prompt(12,SCENARIO,1,GUIDE)+("\n"+SWITCH_RULES if back else "")
        cfg["midfield_screen"]=dict(system=prompt,back_line=back)
        if back:
            cfg["defensive_switch"]={}
    save(folder/"features.json",cfg)
    for f in ("tactics.txt","sampler-checkpoint.txt"):
        shutil.copyfile(SOURCE/f,folder/f)
    return cfg


def warm(folder,cfg):
    hints=cfg["midfield_screen"];counts=Counter()
    for path in sorted(SOURCE.glob("match-*.json")):
        rows=load_match(path)["decisions"]
        for i,r in enumerate(rows):
            cue=briefing(r["state"],rows[max(0,i-30):i],hints["back_line"])
            if cue:
                counts[cue[0]]+=1
    cache=DecisionCache(CACHE,hints["system"],(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            common=[text for text,count in counts.most_common(450)]
            replies=dict(zip(common,pool.map(cache.choose,common),strict=True))
        save(folder/"sampled-development-prompts.json",dict(total=len(counts),observations=sum(counts.values()),sampled=replies))
    finally:
        cache.db.close()


def metrics(game,mode):
    rows=game["decisions"];counts=Counter()
    for i,r in enumerate(rows):
        s=r["state"]
        f=shape(s)
        if f is None:
            continue
        counts["opponent_carrier_ticks"]+=1
        counts["central_lane_screened_ticks"]+=int(f["screened"])
        counts["two_midfielders_goal_side_ticks"]+=int(f["goal_side_mids"]>=2)
        counts["back_to_midfield_within_14m_ticks"]+=int(f["unit_gap"]<=14)
        cue=briefing(s,rows[max(0,i-30):i],mode!="midfield")
        if cue is None:
            continue
        counts["qualifying_ticks"]+=1
        k=r["reply"]
        if k in cue[1]:
            counts[cue[1][k]]+=1
        else:
            counts["other_button"]+=1
        if k=="w" and i+1<len(rows):
            nxt=rows[i+1]["state"]
            counts["switch_changed_player"]+=nxt["active"]!=s["active"]
            counts["switch_from_back_to_midfielder"]+=f["role"] in BACK and nxt["ours_roles"][nxt["active"]] in MIDFIELD
    return counts


def evaluate(stage,mode,seeds):
    folder=OUT/stage/mode
    cfg=configure(folder,mode)
    def matches():
        missing=[s for s in seeds if not (folder/f"match-{s}.json").exists()]
        if missing:
            cmd=[str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--checkpoint",
                 str(SOURCE/"sampler-checkpoint.txt"),"--view","12","--interval","1","--difficulty","medium",
                 "--cache",str(CACHE),"--seeds",*map(str,missing)]
            subprocess.run(cmd,cwd=ROOT,check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(matches)]
        if stage=="development" and mode!="usual" and not (folder/"sampled-development-prompts.json").exists():
            jobs.append(pool.submit(warm,folder,cfg))
        for job in jobs:
            job.result()
    scores=[];counts=Counter()
    for s in seeds:
        g=load_match(folder/f"match-{s}.json")
        assert g["finished"] and g["frames"]==len(g["decisions"])==3001 and g["seed"]==s
        scores.append(g["score"]);counts.update(metrics(g,mode))
    result=dict(**score_totals(scores),scores=scores,shape=dict(counts))
    save(folder/"screening-results.json",result)
    print(stage,mode,{k:v for k,v in result.items() if k not in ("shape","scores")},flush=True)
    return result


def quality(r):
    return r["clean_wins"],-r["goals_against"],r["wins"],r["goals_for"]


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/"design.json",dict(development=SEEDS,confirmation=CONFIRM,policies=MODES,
        test="Same Inkling checkpoint and same medium fixtures. One briefing lets the active midfielder cover the central lane or close the ball. The second also shows defenders a route to keep the back line and the optional native switch when a midfielder is closer. Outside these positions use the frozen risk briefing. Rank by clean wins, then goals allowed, wins and goals scored. Require at least as many wins as the control minus one to advance."))
    modes=MODES
    for stage,seeds in (("development",SEEDS),("confirmation",CONFIRM)):
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            futures={m:pool.submit(evaluate,stage,m,seeds) for m in modes}
            result={m:f.result() for m,f in futures.items()}
        save(OUT/f"{stage}.json",result)
        usable=[m for m in modes[1:] if result[m]["wins"]>=result["usual"]["wins"]-1
                and quality(result[m])>quality(result["usual"])]
        if not usable:
            break
        modes=("usual",max(usable,key=lambda m:quality(result[m])))
