"""Keep the coaches' first-touch advice for the high-risk passes where recovery improved."""
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from fit_own_pass_race import OUT as PROJECT
from match_store import save
from test_central_regain import BASE
from test_own_pass_race import play
from test_restart_flight import qualification,twenty_clean_wins

OUT=PROJECT/"coached-high-risk"


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    source=PROJECT/"coached"
    previous=json.loads((source/"confirmation.json").read_text())
    p,b=previous["coached"]["races"],previous["regular"]["races"]
    assert p["our_touch"]*b["cases"]>b["our_touch"]*p["cases"]
    system=json.loads((source/"design.json").read_text())["system"]
    forecast=json.loads((PROJECT/"forecast.json").read_text())["config"]
    stages=dict(development=list(range(13691,13711)),confirmation=list(range(13711,13751)))
    save(OUT/"design.json",dict(seeds=stages,system=system,method="The coaches' response improved next "
         "touches in the high-risk states of the prior forty games but also intervened on more numerous "
         "moderate-risk passes. The whole policy lost two wins. Keep its exact instructions and geometry, "
         "restrict them to the original 50% risk threshold, and compare on new full medium fixtures. "
         "Require no fewer wins or clean wins, no more goals against, at least 90% of original goals for, "
         "and a strict improvement in clean wins or concessions. Freeze the policy for forty more if it passes."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds,forecast,OUT,system) for m in ("coached_high","regular")}
            a,b=jobs["coached_high"].result(),jobs["regular"].result()
        passed=(a["races"]["coached_decisions"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
        save(OUT/(stage+".json"),dict(coached=a,regular=b,passed=passed))
        print(stage,a,b,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/coached_high","medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
