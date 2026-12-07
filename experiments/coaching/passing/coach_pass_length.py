"""Have Astra and Fable review passing options, then test the new instruction on native branches."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from match_store import load_match,save
from probe_pass_length import OUT,SYSTEM
from pass_length import TACTICS
from player_context import system_prompt
from evaluate_inkling import SCENARIO
from train_pass_length import assess,full,read,SOURCE,CACHE,qualification,twenty_clean_wins

COACH=OUT/"coaching"


def checked(r,base):
    return (not r.get("outside_menu") and r["ga"]<=r["usual_ga"] and r["gf"]>=r["usual_gf"]-1 and
            r["completed"]>=r["usual_completed"]+3 and r["same_order"]>=base["same_order"])


def run():
    COACH.mkdir(exist_ok=True)
    fresh=ROOT/"runs/staged-reliability/medium/20261202T074339299070Z"
    fixtures=json.loads((fresh/"frozen.json").read_text())["seeds"]
    scores=json.loads((fresh/"result.json").read_text())
    assert len(fixtures)==len(scores["scores"])==20
    sample=[]
    for condition in (lambda a,b:a==b,lambda a,b:a>b and b>=2,lambda a,b:a>b and b==1,lambda a,b:b==0):
        seed=next(s for s,(a,b) in zip(fixtures,scores["scores"]) if condition(a,b))
        sample.append(load_match(fresh/f"match-{seed}.json"))
    train=json.loads((OUT/"train.json").read_text());audit=json.loads((OUT/"hosted-choice-audit.json").read_text())["counts"]
    instructions=("Write up to 60 words instructing @ how to decide between a short ground pass and its original long ground or lofted pass. "
        "Inkling sees only field half, carrier pressure, whether receivers coincide, each projected distance and forward gain category, "
        "receiver space, and whether an opponent is in the lane. Both recipients are estimates from the current heading. "
        "Explain when the shorter ball is worth playing, when a loft or a longer pass is safer or gives a better chance, "
        "and how to compare the options without relying on their order. This prompt is used only at this particular decision. "
        "Consider these native two-branch measurements from the same 640 positions on 80 different earlier match seeds: "
        +json.dumps(train)+". The candidate's full fresh medium result was 19 wins, one draw and 10 conceded in 20 matches. "
        "The original unranked passing prompt reversed its selection on 18 of 48 real situations when button order changed. "
        "In 24 hypothetical different-receiver cases switching which receiver and lane were free switched the button choice in all 24. "
        "These are diagnostic cases. Goal and possession measurements come from natural play on each branch.")
    save(COACH/"design.json",dict(fresh_sample=[g["seed"] for g in sample],evidence=train,probe=audit,
        request=instructions,selection="Test the original and each coach prompt on the same native tuning branches. Advance only if all answers stay in the menu, at least three extra completed receipts, no extra conceded, at most one lost goal scored and equivalent or better order stability. Confirm once on 40 reserved seeds, then compare complete matches with both the usual and plain passing controls."))
    if "--brief-only" in sys.argv:
        from football_loop import coach
        load_dotenv(ROOT/".env")
        if not (COACH/"fable.txt").exists():
            (COACH/"fable.txt").write_text(coach(sample,COACH,instructions).strip()+"\n")
        return
    if not (COACH/"fable.txt").exists():
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"--brief-only"],cwd=ROOT,check=True)
    systems={"original":SYSTEM}
    for name in ("astra","fable"):
        text=(COACH/f"{name}.txt").read_text().strip()
        systems[name]=system_prompt(12,SCENARIO,1,TACTICS+"\n"+text)
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    def measure(split,entries):
        rows=read(split)
        reports={name:assess(rows,checkpoint,systems[name]) for name in entries}
        save(COACH/f"{split}.json",reports)
        print(split,reports,flush=True)
        return reports
    tuning=measure("tune",systems)
    allowed=[k for k in ("astra","fable") if checked(tuning[k],tuning["original"])]
    if not allowed:save(COACH/"decision.json",dict(stopped="tune"));return
    best=max(allowed,key=lambda k:(-tuning[k]["ga"],tuning[k]["gf"],tuning[k]["completed"],tuning[k]["same_order"]))
    test=measure("test",["original",best])
    if not checked(test[best],test["original"]):save(COACH/"decision.json",dict(stopped="test",selected=best));return
    seeds=list(range(9613,9653))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(full,k,checkpoint,seeds,systems.get(k,SYSTEM),COACH) for k in ("usual","original",best)}
        results={k:j.result() for k,j in jobs.items()}
    save(COACH/"matches.json",results);r=results[best]
    advance=all(r["clean_wins"]>c["clean_wins"] and r["goals_against"]<=c["goals_against"] and r["wins"]>=c["wins"]-1 and
        r["goals_for"]>=.85*c["goals_for"] and r["passing"]["completed"]>=c["passing"]["completed"] for c in (results["usual"],results["original"]))
    save(COACH/"decision.json",dict(selected=best,advance_to_qualification=advance))
    if advance:
        source=COACH/"matches"/best
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::17]],
            "--cache",str(CACHE)],cwd=ROOT,check=True)
        medium,m=qualification(source,"medium")
        if m["passed"] and twenty_clean_wins(m["scores"]):qualification(medium,"hard")


if __name__=="__main__":run()
