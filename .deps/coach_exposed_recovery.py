"""Have both coaches review full matches and retest their first-touch instructions."""
from concurrent.futures import ThreadPoolExecutor
import json

from dotenv import load_dotenv
from audit_new_qualifications import audit
from branch_runner_or_carrier import ROOT
from exposed_recovery import messages
from football_loop import coach
from match_store import load_match,save
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import acceptable
from test_exposed_recovery import OUT as PROJECT,play
from test_restart_flight import qualification,twenty_clean_wins

OUT=PROJECT/"coach-review"


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    report=json.loads((PROJECT/"development.json").read_text())
    field,base=(PROJECT/"development"/m for m in ("field","regular"))
    diff=[]
    for p in sorted(field.glob("match-*.json")):
        a=load_match(p);b=load_match(base/p.name)
        diff.append((a["score"][1]-b["score"][1],a["seed"]))
    ordered=sorted(diff)
    seeds=[ordered[0][1],ordered[-1][1]]
    games=[load_match(field/f"match-{s}.json") for s in seeds]
    samples=[]
    for g in games:
        for i,row in enumerate(g["decisions"]):
            cue=messages(g,i)
            if cue:
                samples.append(dict(seed=g["seed"],observation=cue[1]["content"],chosen=row["reply"]))
    request=("Give a replacement instruction specifically for the FIRST touch on a contested recovery in our half "
         "when at most one outfield teammate is goal-side. The player acts once. It then resumes its usual tactics. "
         "The visible report includes field-side challenger direction, existing aim, whether a safe short lane is "
         "already aligned, and a direction for a touch into space. Choices vary. You can only select a displayed "
         "button. Examine both successful and harmful real matches. End your reply with one line starting "
         "FIRST TOUCH followed by a standalone compact instruction of at most 50 words for this moment. "
         "Here are the twenty-game paired results and the actual input/output samples. "+json.dumps(dict(
             paired=report,samples=samples[:18])))
    save(OUT/"evidence.json",dict(seeds=seeds,paired=report,samples=samples,request=request))
    target=OUT/"fable.txt"
    if not target.is_file():
        target.write_text(coach(games,OUT,request).strip()+"\n")
    raw=target.read_text()
    if "FIRST TOUCH" not in raw:
        raise ValueError("Inspect coach response for the first-touch instruction")
    instruction=raw.rsplit("FIRST TOUCH",1)[-1].strip("*: \n")
    system="You control @ and attack right. "+instruction+" Choose one displayed button."+MENU_SUFFIX
    stages=dict(development=list(range(14295,14315)),confirmation=list(range(14315,14355)))
    save(OUT/"design.json",dict(system=system,seeds=stages,method="Freeze the coaches' replacement line before "
         "playing new fixtures. Same observations, buttons and first-touch trigger, with the audited offside "
         "player as control. Require the original win, clean-win, goals and own-half scoring-loss criteria."))
    for stage,ss in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,ss,system,OUT) for m in ("regular","coached")}
            a,b=jobs["coached"].result(),jobs["regular"].result()
        passed=(a["recoveries"]["shown"]>0 and acceptable(a,b) and
                a["recoveries"]["goals_after_loss"]<=b["recoveries"]["goals_after_loss"])
        save(OUT/(stage+".json"),dict(coached=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/coached","medium")
        audit(folder,LATEST,"paired-offside-player")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
