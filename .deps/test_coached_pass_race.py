"""Compare the coach revision on identical fixtures and qualify it only on match outcomes."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from defensive_switch import SWITCH_RULES
from fit_own_pass_race import OUT as PROJECT
from match_store import save
from sampling_protocol import MENU_SUFFIX
from test_central_regain import BASE
from test_own_pass_race import play
from test_regain_distribution import read
from test_restart_flight import qualification,twenty_clean_wins

OUT=PROJECT/"coached"


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    text=(PROJECT/"coaching/fable.txt").read_text()
    section=text.split("**After our pass, when control has switched to you**",1)[1].strip()
    brief=" ".join(line.removeprefix("- ").strip() for line in section.splitlines() if line.strip())
    system=("You control the selected teammate after our pass. Our goal is on the left. "+brief+
            " Choose one displayed button.\n"+SWITCH_RULES+MENU_SUFFIX)
    forecast=json.loads((PROJECT/"forecast.json").read_text())["config"]
    dev=list(range(13587,13611))
    confirm=list(range(13651,13691))
    save(OUT/"design.json",dict(system=system,development=dev,confirmation=confirm,method=(
        "Use Astra's draft as reviewed by Fable. Show time advantage, an actual covering outfielder "
        "if present, and whether the interception estimate reaches half. Include moderate risks between "
        "25% and 50% so that a safe early arrival and cover can change the choice. Use the exact comparator "
        "from the initial 24 full games. Track who gets the next touch and goals in the following ten "
        "seconds. Confirm on 40 different fixtures only with no loss of wins or "
        "clean wins, no more concessions, 90% of goals for, and a defensive improvement.")))
    for stage,seeds in (("development",dev),("confirmation",confirm)):
        if stage=="development":
            a=play(stage,"coached",seeds,forecast,OUT,system)
            ref=read(PROJECT/"development.json")["results"]
            b=ref["regular"]
            control=ref["read"]
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,forecast,OUT,system) for m in ("coached","regular")}
                a,b=jobs["coached"].result(),jobs["regular"].result()
            control=None
        passed=(a["races"]["coached_decisions"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]))
        save(OUT/(stage+".json"),dict(coached=a,regular=b,initial_prompt=control,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/coached","medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
