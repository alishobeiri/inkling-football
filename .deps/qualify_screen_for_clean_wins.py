"""Run a fresh clean-win test for the replicated defensive gain, recording its scoring tradeoff."""
import json

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT
from match_store import save
from test_defensive_intent import OUT
from test_restart_flight import qualification,twenty_clean_wins


if __name__=="__main__":
    root=OUT/"back-pass-only"
    results=[json.loads((root/f).read_text()) for f in ("development.json","screen-confirmation.json")]
    assert all(r["backpass_screen"]["clean_wins"]>r["original"]["clean_wins"] and
               r["backpass_screen"]["goals_against"]<r["original"]["goals_against"] for r in results)
    assert sum(r["backpass_screen"]["wins"] for r in results)>=sum(r["original"]["wins"] for r in results)
    save(root/"clean-win-design.json",dict(test="Freeze the screening-only candidate after both independent groups "
         "had more clean wins and fewer goals conceded. The original no-scoring-regression rule failed: "
         "screening scored four fewer goals in sixty while winning the same number of matches. Evaluate once "
         "on twenty unused seeds for the user's clean-win objective and replay the incumbent on the same seeds."))
    folder,r=qualification(root/"confirmation/backpass_screen","medium")
    audit(folder,PARENT,"paired-switch-only")
    save(root/"clean-win-qualification.json",dict(folder=str(folder),passed=r["passed"]))
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")
