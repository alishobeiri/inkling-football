"""Compare the effect of downranking distant slide tackles in the normal action ranking."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

from action_availability import distant_slide
from audit_turnover_steps import OUT as TRANSITIONS, events, totals
from match_analysis import score_totals
from match_store import save
from player_context import messages_at
from test_restart_flight import CACHE, ROOT, fixtures, qualification, twenty_clean_wins
from test_running_ball import compare
from test_transition_handoff import settings

OUT = TRANSITIONS / "distant-slide"


def measure(stage, mode, seeds):
    cfg = settings("original")
    if mode != "original":
        cfg["action_availability"] = mode
    scores, turns = [], []
    counts = Counter()
    for g in fixtures(OUT/stage/mode, cfg, seeds):
        scores.append(g["score"])
        turns.extend(events(g))
        for i, row in enumerate(g["decisions"]):
            s = row["state"]
            if row["reply"] == "t":
                counts["slides"] += 1
                counts["distant_slides"] += distant_slide(s, "slide_reach")
            if mode != "original" and distant_slide(s, mode):
                # Verify the changed ranking actually changed a hosted decision in this position.
                parent = dict(g, features=dict(cfg, action_availability="duplicate_only"))
                before = messages_at(parent, i)[-1]["content"]
                if "preference is t=" in before and messages_at(g, i)[-1]["content"] != before:
                    counts["offered_new_order"] += 1
                    counts["steered"] += row["reply"] != "t"
    return dict(**score_totals(scores), scores=scores, balls=counts, first_steps=totals(turns))


def confirm_scoring():
    mode = "slide_reach_own_half"
    stage = "scoring-confirmation"
    seeds = list(range(11573, 11613))
    dev = json.loads((OUT/"development.json").read_text())
    save(OUT/"scoring-confirmation-design.json", dict(seeds=seeds, mode=mode,
         reason="The own-half policy tied both defensive metrics and wins in development, reduced unreachable "
                "slides, and increased goals scored. Test this single choice on all forty unused fixtures. "
                "Require at least as many wins and clean wins, no more goals conceded, no fewer goals scored, "
                "a strict improvement in at least one goal total and fewer unreachable slides."))
    def enough(a,b):
        return (a["wins"] >= b["wins"] and a["clean_wins"] >= b["clean_wins"]
                and a["goals_against"] <= b["goals_against"] and a["goals_for"] >= b["goals_for"]
                and (a["goals_against"] < b["goals_against"] or a["goals_for"] > b["goals_for"])
                and a["balls"]["distant_slides"] < b["balls"]["distant_slides"])
    assert enough(dev[mode], dev["original"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {m:pool.submit(measure, stage, m, seeds) for m in ("original",mode)}
        report = {m:j.result() for m,j in jobs.items()}
    save(OUT/(stage+".json"), report)
    advance = enough(report[mode],report["original"])
    save(OUT/"scoring-confirmation-decision.json",dict(advance=advance))
    print(stage, {m:[v[k] for k in ("wins","clean_wins","goals_for","goals_against","balls")] for m,v in report.items()}, flush=True)
    if advance:
        folder = OUT/stage/mode
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",
                        *[str(folder/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],check=True,cwd=ROOT)
        fresh, result = qualification(folder,"medium")
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(fresh,"hard")


if __name__ == "__main__":
    if "--confirm-scoring" in sys.argv:
        confirm_scoring()
    else:
        compare(OUT, dict(development=list(range(11553, 11573)), confirmation=list(range(11573, 11613))),
            ("original","slide_reach_own_half","slide_reach"), measure,
            "When the ball is loose or theirs and the outfielder stays over seven metres from its projected "
            "path over four ticks, subtract three logit units from sliding. Compare applying the change in "
            "our half or over the whole pitch. Use the original availability and duplicate handling for "
            "all other actions. Judge the changed player by clean wins and goals conceded, retaining "
            "85% of the attack and within one win on 20 then 40 independent paired medium fixtures.")
