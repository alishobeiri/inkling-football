"""Compare steering and a native switch when a held sprint is carrying us away after losing possession."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_turnover_steps import events, totals
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import ROOT, SCENARIO, CACHE, fixtures, qualification, twenty_clean_wins
from transition_handoff import GUIDE, briefing

SOURCE = ROOT / "runs/staged-reliability/medium/20261202T123734152293Z"
OUT = ROOT / "runs/tinker-imitation/concession-risk/turnover-first-steps/held-sprint-handoff"


def settings(mode):
    fs = json.loads((SOURCE / "features.json").read_text())
    if mode != "original":
        switch = mode == "switch"
        if switch:
            fs["defensive_switch"] = {}
        prompt = system_prompt(12, SCENARIO, 1, GUIDE) + ("\n" + SWITCH_RULES if switch else "")
        fs["transition_handoff"] = dict(system=prompt + MENU_SUFFIX, switch=switch)
    return fs


def measure(stage, mode, seeds, destination=OUT, config=settings, menu=briefing):
    scores, steps = [], []
    choices = Counter()
    for game in fixtures(destination / stage / mode, config(mode), seeds):
        scores.append(game["score"])
        steps.extend(events(game))
        if mode == "original":
            continue
        rows = game["decisions"]
        for i, row in enumerate(rows):
            cue = menu(game, i)
            if cue:
                key = row["reply"]
                assert key in cue[1]
                choices["displayed"] += 1
                choices["switch" if key == "w" else "hold" if key == "5" else "turn"] += 1
                if key == "w" and i + 1 < len(rows):
                    choices["switched_next_tick"] += row["state"]["active"] != rows[i+1]["state"]["active"]
    return dict(**score_totals(scores), scores=scores, first_steps=totals(steps), choices=choices)


def compare(destination, stages, modes, config, menu, method):
    destination.mkdir(exist_ok=True)
    save(destination / "design.json", dict(stages=stages, parent=str(SOURCE), method=method,
         advancement="Compare on the same 20 then 40 fixtures. Advance with a real intervention, fewer conceded goals or "
         "more clean wins with neither defensive metric worse, at most one fewer win and at least 85% of goals for."))
    for stage, seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs = {m:pool.submit(measure, stage, m, seeds, destination, config, menu) for m in modes}
            report = {m:j.result() for m,j in jobs.items()}
        save(destination / f"{stage}.json", report)
        print(stage, {k:[v[f] for f in ("wins","clean_wins","goals_for","goals_against","choices")] for k,v in report.items()}, flush=True)
        parent = report["original"]
        eligible = [m for m in modes[1:] if
                    ((r:=report[m])["choices"].get("turn",0) or r["choices"].get("switch",0))
                    and r["clean_wins"] >= parent["clean_wins"] and r["goals_against"] <= parent["goals_against"]
                    and (r["clean_wins"] > parent["clean_wins"] or r["goals_against"] < parent["goals_against"])
                    and r["wins"] >= parent["wins"]-1 and r["goals_for"] >= .85*parent["goals_for"]]
        if not eligible:
            save(destination / "decision.json", dict(stopped=stage))
            return
        winner = max(eligible, key=lambda m:(report[m]["clean_wins"], -report[m]["goals_against"],report[m]["goals_for"]))
        modes = ["original", winner]
    folder = destination / "confirmation" / winner
    subprocess.run([str(ROOT/".football/bin/python"), "verify_evaluation.py",
                    *[str(folder/f"match-{s}.json") for s in seeds[::15]], "--cache", str(CACHE)], check=True, cwd=ROOT)
    fresh, result = qualification(folder, "medium")
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(fresh, "hard")


if __name__ == "__main__":
    stages = dict(development=list(range(11133,11153)), confirmation=list(range(11153,11193)))
    compare(OUT, stages, ["original","steer","switch"], settings, briefing,
            "Both variants name the held sprint and offer a turn goal-side when a teammate is clearly closer. "
            "The switch variant also offers one native request per eight ticks. Every choice is hosted Inkling's.")
