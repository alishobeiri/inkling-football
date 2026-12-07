"""Freeze the usual-button control selected in the forty-match marking experiment."""
import json

from audit_new_qualifications import audit
from branch_guard_receiver import PARENT, PLAYERS
from match_store import save
from test_restart_flight import qualification, twenty_clean_wins


if __name__ == "__main__":
    root = PLAYERS / "terse-marking"
    scores = json.loads((root / "confirmation.json").read_text())
    candidate = scores["neutral_usual"]
    baseline = scores["original"]
    assert len(candidate["scores"]) == len(baseline["scores"]) == 40
    assert candidate["choices"]["changed_matches"] > 0
    assert candidate["clean_wins"] > baseline["clean_wins"] and candidate["wins"] >= baseline["wins"]
    assert candidate["goals_for"] >= baseline["goals_for"] and candidate["goals_against"] < baseline["goals_against"]
    source = root / "confirmation/neutral_usual"
    save(root / "usual-buttons-design.json", dict(
        selected_after_comparison=str(source),
        test="Freeze the terse usual-button control chosen after inspecting the forty medium fixtures. "
             "Evaluate once on twenty unseen medium seeds. Replay and run the incumbent on the same seeds. "
             "Hard requires twenty verified clean wins."))
    folder, result = qualification(source, "medium")
    audit(folder, PARENT, "paired-switch-only")
    save(root / "usual-buttons-fresh.json", dict(folder=str(folder), passed=result["passed"]))
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(folder, "hard")
