"""Validate the early turnover cue and compare first steps and scores in complete medium matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
import json
import subprocess
import sys

from anticipate_loss import GUIDE, briefing
from audit_running_balls import fixtures as archived
from audit_turnover_steps import events, totals, OUT as TRANSITIONS
from match_analysis import score_totals
from match_store import load_match, save
from player_context import messages_at, system_prompt
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved
from test_restart_flight import CACHE, ROOT, SCENARIO, fixtures, qualification, twenty_clean_wins
from test_transition_handoff import settings

OUT = TRANSITIONS / "before-opponent-touch"
SYSTEM = system_prompt(12, SCENARIO, 1, GUIDE) + MENU_SUFFIX
RAW = OUT
if "--calibrated" in sys.argv:
    OUT = RAW / "calibrated"


@lru_cache(maxsize=1)
def forecast_model():
    return json.loads((OUT / "model.json").read_text())["model"]


def config(mode):
    fs = settings("original")
    if mode != "original":
        fs["anticipate_loss"] = dict(approach=mode, system=SYSTEM)
        if OUT != RAW:
            fs["anticipate_loss"]["forecast"] = forecast_model()
    return fs


def verify_forecast(path):
    game = load_match(path)
    game["features"] = config("recover")
    rows = game["decisions"]
    c = Counter()
    for i, r in enumerate(rows[:-6]):
        cue = briefing(game, i)
        if cue is None:
            continue
        c["offered"] += 1
        for delta, row in enumerate(rows[i+1:i+7], 1):
            s = row["state"]
            if s["mode"] != "normal" or s["score"] != r["state"]["score"]:
                break
            if s["possession"][0] != -1:
                if s["possession"][0] == 1:
                    c["opponent_in_six"] += 1
                    c["opponent_in_three"] += delta <= 3
                else:
                    c["ours_first"] += 1
                break
    return c


def measure(stage, mode, seeds):
    scores, turns = [], []
    choices = Counter()
    for game in fixtures(OUT / stage / mode, config(mode), seeds):
        scores.append(game["score"])
        turns.extend(events(game))
        if mode == "original":
            continue
        for i, row in enumerate(game["decisions"]):
            cue = briefing(game, i)
            if cue is not None:
                assert messages_at(game, i)[-1]["content"] == cue[0] and row["reply"] in cue[1]
                choices.update(offered=1, changed=row["reply"] == cue[1][1])
    return dict(**score_totals(scores), first_steps=totals(turns), choices=choices, scores=scores)


def qualifies(candidate, parent):
    c, p = candidate["first_steps"], parent["first_steps"]
    return (candidate["choices"]["changed"] > 0 and improved(candidate, parent)
            and c["away"]*p["eligible"] < p["away"]*c["eligible"])


def main():
    OUT.mkdir(exist_ok=True)
    stages = dict(development=list(range(11493, 11513)), confirmation=list(range(11513, 11553)))
    paths = archived() if OUT == RAW else [ROOT / p for p in json.loads((OUT / "split.json").read_text())["test"]]
    save(OUT / "design.json", dict(stages=stages,
         forecast="The opponent must touch first within six ticks on at least 75% of at least 60 offers in archived games.",
         comparison="After the first convincing loose-ball race won by an opponent, if the ranked movement points "
                    "away, offer releasing direction or recovering before the touch. Require lower proportion of "
                    "away first steps, improving clean wins or concessions with neither worse, at least 85% "
                    "of parent scoring and within one win on 20 then 40 new full games before qualification."))
    with ProcessPoolExecutor(max_workers=4) as pool:
        forecast = sum(pool.map(verify_forecast, paths), Counter())
    save(OUT / "forecast.json", dict(games=len(paths), **forecast))
    print("forecast", len(paths), dict(forecast), flush=True)
    if forecast["offered"] < (60 if OUT == RAW else 20) or forecast["opponent_in_six"] < .75 * forecast["offered"]:
        save(OUT / "decision.json", dict(stopped="forecast"))
        return
    modes = ("original", "recover", "brake")
    for stage, seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs = {m:pool.submit(measure, stage, m, seeds) for m in modes}
            results = {m:j.result() for m, j in jobs.items()}
        save(OUT / (stage + ".json"), results)
        for m, r in results.items():
            print(stage, m, [r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")],
                  [r["first_steps"][k] for k in ("away","eligible")], flush=True)
        valid = [m for m in modes[1:] if qualifies(results[m], results["original"])]
        if not valid:
            save(OUT / "decision.json", dict(stopped=stage))
            return
        winner = max(valid, key=lambda m:(results[m]["clean_wins"], -results[m]["goals_against"], results[m]["goals_for"]))
        modes = ("original", winner)
    source = OUT / "confirmation" / winner
    subprocess.run([str(ROOT/".football/bin/python"), "verify_evaluation.py",
                    *[str(source / f"match-{s}.json") for s in seeds[::15]], "--cache", str(CACHE)], check=True, cwd=ROOT)
    fresh, result = qualification(source, "medium")
    if result["passed"] and twenty_clean_wins(result["scores"]):
        qualification(fresh, "hard")


if __name__ == "__main__":
    main()
