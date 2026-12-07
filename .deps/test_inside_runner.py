"""Check early receiver identification and test the resulting prompt on paired medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_inside_receptions import scan
from inside_runner import GUIDE,read,cover
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt
from test_clearance_heading import CACHE,CONTROLS,DEV,SCENARIO,SOURCE

OUT=SOURCE.parent/"inside-runner"
CONFIRM=list(range(8401,8441))
LEARNED="--imminent" in sys.argv
COACHED="--coached" in sys.argv
FORECAST=OUT/"forecast"
if LEARNED:
    OUT=SOURCE.parent/"winger-cover";CONFIRM=list(range(8441,8481))
if COACHED:
    OUT=SOURCE.parent/"inside-runner/coaching";CONFIRM=list(range(8481,8521))


def settings(mode):
    cfg=json.loads((SOURCE/"features.json").read_text())
    if mode!="usual":
        if COACHED:
            model=json.loads((FORECAST/"model.json").read_text())
            cfg["wing_marking"]=dict(**model,system=system_prompt(12,SCENARIO,1,(OUT/"fable.txt").read_text().strip()))
        elif LEARNED:
            from winger_cover import GUIDE as guide
            model=json.loads((FORECAST/"model.json").read_text())
            cfg["winger_cover"]=dict(**model,mode=mode,system=system_prompt(12,SCENARIO,1,guide))
        else:
            model=json.loads((ROOT/"runs/tinker-imitation/opponent-pass-forecast/model.json").read_text())
            cfg["inside_runner"]=dict(**model,phase=mode,system=system_prompt(12,SCENARIO,1,GUIDE))
    return cfg


def control(seed):
    return CONTROLS[int(seed>=7600)]/f"match-{seed}.json"


def recognition(paths):
    totals=Counter()
    for match,path in enumerate(paths,1):
        g=load_match(path);goals,passes=scan(g,match);rows=g["decisions"]
        g["features"]=settings("read")
        totals["passes"]+=len(passes)
        for p in passes:
            r,t=p["release"],p["receive"]
            for stage,tick in (("before",r-5),("flight",r+2)):
                if tick<0 or tick>=t:continue
                s=rows[tick]["state"]
                if stage=="before" and s["possession"]!=[1,p["passer"]]:continue
                if stage=="flight" and s["possession"][0]!=-1:continue
                totals[stage+"_eligible"]+=1
                event=read(g,tick)
                if event is None:continue
                totals[stage+"_identified"]+=1
                correct=event[2]==p["receiver"]
                totals[stage+"_correct"]+=correct
                if cover(s,event) is not None:
                    totals[stage+"_actionable"]+=1
                    totals[stage+"_actionable_correct"]+=correct
        # Score the first actionable cue per passer spell, including possessions that end without a pass.
        last=None;alerted=False
        for i,row in enumerate(rows):
            s=row["state"];side,owner=s["possession"]
            if side!=1 or s["mode"]!="normal":
                last=None;continue
            if owner!=last:alerted=False;last=owner
            if alerted:continue
            event=read(g,i)
            if event is None or cover(s,event) is None:continue
            alerted=True;totals["prepass_alerts"]+=1
            for future in rows[i+1:i+29]:
                v=future["state"];team,player=v["possession"]
                if v["mode"]!="normal" or v["score"]!=s["score"] or team==0:break
                if team==1 and player!=owner:
                    totals["alert_followed_by_pass"]+=1
                    totals["alert_correct_receiver"]+=player==event[2]
                    break
    return dict(totals)


def evaluate(stage,mode,seeds):
    folder=OUT/stage/mode
    if stage!="development" or mode!="usual":
        folder.mkdir(parents=True,exist_ok=True);save(folder/"features.json",settings(mode))
        for f in ("sampler-checkpoint.txt","tactics.txt"):shutil.copyfile(SOURCE/f,folder/f)
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),
                        "--view","12","--interval","1","--difficulty","medium","--checkpoint",str(folder/"sampler-checkpoint.txt"),
                        "--cache",str(CACHE),"--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    totals=Counter();scores=[]
    for i,seed in enumerate(seeds,1):
        path=control(seed) if stage=="development" and mode=="usual" else folder/f"match-{seed}.json"
        g=load_match(path);assert g["finished"] and g["seed"]==seed and len(g["decisions"])==g["frames"]==3001
        scores.append(g["score"]);goals,passes=scan(g,i)
        totals["inward_passes"]+=len(passes);totals["subsequent_goals"]+=sum(bool(v["inward_passes"]) for v in goals)
    return dict(**score_totals(scores),scores=scores,wing=totals)


def rank(item):
    return item["clean_wins"],-item["goals_against"],item["wins"],item["goals_for"]


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    stages=["track","line"] if LEARNED else ["flight","read"]
    if (LEARNED or COACHED) and not json.loads((FORECAST/"held-out.json").read_text())["advance"]:sys.exit()
    detail=("A separately trained forecast reads the winger's last eight ticks. Track offers goal-side cover before an imminent inward pass. Line limits how far a back can leave his unit. Inkling chooses between a covering movement and the original action." if LEARNED else
            "Flight reads only the observed inward ball trajectory. Read also identifies a likely inside runner before release, when a teammate can contain the winger. Inkling chooses the normal option or a movement to cover goal-side.")
    if COACHED:
        stages=["coached"]
        detail="Use the two coaches' frozen briefing, explicit goal-side position, teammate cover and distance. Order the two buttons by their native enumeration. Compare the full scores."
    save(OUT/"design.json",dict(development=DEV,confirmation=CONFIRM,phases=stages,
         review="The illustrated qualification is excluded from development and confirmation.",
         test=detail+" Rank by clean wins, concessions, wins, and goals scored. Require an increase in clean wins, no additional goals conceded and at most one win lost, then compare against the same baseline on forty unused medium fixtures."))
    if sys.argv[1:] == ["--recognition"]:
        rep=SOURCE.parent/"clearance-heading/confirmation/usual"
        save(OUT/"recognition.json",dict(development=recognition([control(s) for s in DEV]),
                                        replication=recognition(sorted(rep.glob("match-*.json")))))
        print((OUT/"recognition.json").read_text(),flush=True);sys.exit()
    modes=["usual",*stages]
    for stage,seeds in (("development",DEV),("confirmation",CONFIRM)):
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(evaluate,stage,m,seeds) for m in modes}
            r={m:f.result() for m,f in jobs.items()}
        save(OUT/f"{stage}.json",r)
        print(stage,{m:(rank(v),v["wing"]) for m,v in r.items()},flush=True)
        best=max(modes[1:],key=lambda m:rank(r[m]));old,new=r["usual"],r[best]
        if (new["clean_wins"]<=old["clean_wins"] or new["goals_against"]>old["goals_against"]
                or new["wins"]<old["wins"]-1):break
        modes=["usual",best]
        if stage=="confirmation":
            from qualify_defensive_trials import qualification,twenty_clean_wins
            source=OUT/stage/best
            subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*map(str,sorted(source.glob("match-*.json"))[::13]),
                            "--cache",str(CACHE)],cwd=ROOT,check=True)
            medium,m=qualification(source,"medium")
            if m["passed"] and twenty_clean_wins(m["scores"]):qualification(medium,"hard")
