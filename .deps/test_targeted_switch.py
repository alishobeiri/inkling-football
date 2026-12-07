"""Compare one switch and informed retries by the same hosted player on paired full matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache,SCENARIO
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt
from single_player_switch import GUIDE,messages,switch_window,target_midfielder
from test_midfield_screen import CACHE,OUT as PARENT,SOURCE,SEEDS,quality

OUT=PARENT/"switch-series-matches"
PROBE=PARENT/"switch-sequences"
SPACING={"immediate":1,"one-tick-gap":2,"two-tick-gap":3,"three-tick-gap":4}
CONFIRM=list(range(7511,7551))


def wait_for(path):
    due=time.monotonic()+3*3600
    while not path.exists():
        if time.monotonic()>=due:
            raise TimeoutError(f"Unfinished source: {path}")
        time.sleep(3)
    return json.loads(path.read_text())


def choose_spacing():
    rr=wait_for(PROBE/"development.json")
    return max(SPACING,key=lambda k:(rr[k]["reached_target"],-rr[k]["conceded"],
               -rr[k]["returned_to_previous_shirt"],-rr[k]["switch_presses"],-SPACING[k]))


def configuration(folder,mode):
    folder.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":
        strategy=choose_spacing() if mode in ("repeat","cycle-aware","forecast","motion") else "once"
        cfg["defensive_switch"]={}
        cfg["targeted_switch"]=dict(system=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES,
             spacing=SPACING.get(strategy,1),max_taps=4 if mode=="repeat" else 1,window=13)
        if mode in ("cycle-aware","forecast","motion"):
            cfg["targeted_switch"].update(max_taps=8,window=30,memory_ticks=60,wait_on_cycle=True)
        if mode=="motion":
            cfg["switch_motion_read"]=True
            cfg["targeted_switch"]["system"]=system_prompt(12,SCENARIO,1,GUIDE+
                " A teammate can keep tracking back while you control a defender. If the midfielder is already "
                "recovering into the lane, consider keeping the defender in shape. If the midfielder is drifting "
                "away, taking control may help. Movement and sprint can stay held across a switch.")+"\n"+SWITCH_RULES
        if mode=="forecast":
            cfg["switch_forecast"]=json.loads((PARENT/"switch-forecast/model.json").read_text())
    save(folder/"features.json",cfg)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        shutil.copyfile(SOURCE/name,folder/name)
    return cfg


def audit(g,cfg):
    rows=g["decisions"];counts=Counter();examples=[]
    for i,r in enumerate(rows):
        if r["reply"]!="w":
            continue
        s=r["state"];hist=rows[max(0,i-cfg.get("memory_ticks",35)):i]
        win=switch_window(s,hist,cfg)
        counts["native_taps"]+=1
        if not win:
            counts["other_taps"]+=1
            continue
        dest,phase,visited=win
        counts[phase+"_taps"]+=1
        if phase!="start":
            continue
        assert dest==target_midfielder(s)
        reached=None;presses=[];chain=[s["active"]]
        end=min(i+cfg["window"],len(rows)-1)
        for j in range(i,end):
            cur=rows[j]["state"];nxt=rows[j+1]["state"]
            if cur["mode"]!="normal" or cur["possession"][0]==0 or cur["score"]!=s["score"]:
                break
            if rows[j]["reply"]=="w":
                presses.append(j-i)
            if nxt["active"]!=chain[-1]:
                chain.append(nxt["active"])
            if nxt["active"]==dest and nxt["mode"]=="normal" and nxt["possession"][0]!=0:
                reached=j-i+1
                break
        counts["sequences_with_retries"]+=len(presses)>1
        counts["exact_shirt_reached"]+=reached is not None
        counts["exact_shirt_after_retry"]+=reached is not None and len(presses)>1
        counts["returned_to_previous_shirt"]+=len(set(chain))<len(chain)
        examples.append(dict(seed=g["seed"],frame=i,target=dest,chain=chain,press_ticks=presses,arrived_at=reached))
    return counts,examples


def warm(cfg):
    counts=Counter()
    for p in sorted(SOURCE.glob("match-*.json")):
        g=load_match(p);g["features"]=cfg
        for i in range(len(g["decisions"])):
            msg=messages(g,i)
            if msg:
                counts[msg[-1]["content"]]+=1
    system=cfg["targeted_switch"]["system"]
    cache=DecisionCache(CACHE,system,(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(cache.choose,[txt for txt,n in counts.most_common(300)]))
    finally:
        cache.db.close()


def play(stage,mode,seeds):
    if mode=="usual" and stage=="development":
        return wait_for(PARENT/stage/mode/"screening-results.json")
    folder=OUT/stage/mode
    cfg=configuration(folder,mode)
    missing=[s for s in seeds if not (folder/f"match-{s}.json").exists()]
    if missing:
        cmd=[str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12","--interval","1",
             "--difficulty","medium","--checkpoint",str(SOURCE/"sampler-checkpoint.txt"),"--cache",str(CACHE),
             "--seeds",*map(str,missing)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(subprocess.run,cmd,check=True,cwd=ROOT)]
            if stage=="development" and mode=="once":
                jobs.append(pool.submit(warm,cfg))
            for job in jobs:
                job.result()
    counts=Counter();examples=[];scores=[]
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json")
        assert g["finished"] and g["seed"]==seed and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"])
        if mode!="usual":
            c,attempts=audit(g,cfg["targeted_switch"]);counts.update(c);examples.extend(attempts)
    report=dict(**score_totals(scores),scores=scores,switches=dict(counts))
    save(folder/"switch-report.json",dict(report,attempts=examples))
    return report


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==["--motion"]:
        save(OUT/"motion-design.json",dict(seeds=SEEDS,
             comparison="Use the same single-player retry rules, with the desired midfielder's present recovery direction and the current player's held movement. Compare with the cycle-aware policy and the usual policy on identical medium fixtures."))
        trial=play("development","motion",SEEDS)
        control=wait_for(OUT/"cycle-development.json")
        save(OUT/"motion-development.json",dict(**control,motion=trial))
        print("Motion-informed",trial["wins"],trial["clean_wins"],trial["goals_for"],trial["goals_against"],flush=True)
        sys.exit()
    if sys.argv[1:]==["--forecast"]:
        test_seeds=list(range(7601,7621))
        save(OUT/"forecast-design.json",dict(seeds=test_seeds,
             comparison="Test a prediction of the next controlled shirt with cycle-aware switching against the identical prompt without the prediction and the usual control. All three policies face the same twenty medium fixtures. Run only if the next-shirt estimate beats the nearest-teammate and unchanged-shirt baselines on independent native replays."))
        audit_result=wait_for(PARENT/"switch-forecast/held-out.json")["held_out"]
        if any(r["exact"]<=max(r["nearest"],r["stayed"]) for r in
               (audit_result["initial"],audit_result["repeat"])):
            print("The forecast did not improve on a simple destination baseline.",flush=True)
            sys.exit()
        modes=["usual","cycle-aware","forecast"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures={m:pool.submit(play,"forecast-validation",m,test_seeds) for m in modes}
            result={m:f.result() for m,f in futures.items()}
        save(OUT/"forecast-validation.json",result)
        print("Forecast fixtures",{m:(r["wins"],r["clean_wins"],r["goals_against"]) for m,r in result.items()},flush=True)
        sys.exit()
    if sys.argv[1:]==["--cycle-aware"]:
        save(OUT/"cycle-design.json",dict(development=SEEDS,confirmation=CONFIRM,
             comparison="Allow more time to reach the named midfielder. After at least two presses, delay a further attempt from a previously tried shirt until the ball or midfielder has shifted by 2.5 metres. Every attempt remains Inkling's decision. Select on clean wins and goals conceded."))
        for stage,seeds in (("development",SEEDS),("confirmation",CONFIRM)):
            trial=play(stage,"cycle-aware",seeds)
            if stage=="development":
                typical=wait_for(PARENT/stage/"usual/screening-results.json")
            else:
                earlier=wait_for(OUT/"development.json")
                active=any(quality(r)>quality(earlier["usual"]) and r["wins"]>=earlier["usual"]["wins"]-1
                           for m,r in earlier.items() if m!="usual")
                typical=wait_for(OUT/stage/"usual/switch-report.json") if active else play(stage,"usual",seeds)
            save(OUT/f"cycle-{stage}.json",dict(usual=typical,cycle_aware=trial))
            print(stage,"cycle-aware",trial["wins"],trial["clean_wins"],trial["goals_against"],flush=True)
            if quality(trial)<=quality(typical) or trial["wins"]<typical["wins"]-1:
                break
        sys.exit()
    save(OUT/"design.json",dict(development=SEEDS,confirm=CONFIRM,
        objective="Compare the same checkpoint in single-player medium 11v11. No instruction, one requested switch, or up to four individually chosen native switches toward the same named midfielder. Choose retry spacing on the 20 development replay seeds only. Use the same first-switch prompt in both policies. Advance only if clean wins, then goals against, wins and goals scored improve over usual, with at most one fewer win."))
    modes=["usual","once","repeat"]
    for stage,seeds in (("development",SEEDS),("confirmation",CONFIRM)):
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            futures={m:pool.submit(play,stage,m,seeds) for m in modes}
            result={m:f.result() for m,f in futures.items()}
        save(OUT/f"{stage}.json",result)
        print(stage,{m:(r["wins"],r["clean_wins"],r["goals_for"],r["goals_against"]) for m,r in result.items()},flush=True)
        candidates=[m for m in modes if m!="usual" and quality(result[m])>quality(result["usual"])
                    and result[m]["wins"]>=result["usual"]["wins"]-1]
        if not candidates:
            break
        modes=["usual",max(candidates,key=lambda m:quality(result[m]))]
