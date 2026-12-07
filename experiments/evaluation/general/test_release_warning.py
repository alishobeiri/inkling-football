"""Measure the coach and the live kick-timing cue on identical decisions, then paired new games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_guard_receiver import CACHE, PARENT, SCENARIO
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match, save
from outlet_clock import briefing
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_circulation import OUT, SYSTEM, receipt
from test_restart_flight import fixtures, qualification, twenty_clean_wins

FOLDER = OUT / "release-clock"


def probe(model, systems):
    examples = []
    checkpoints = (PARENT / "sampler-checkpoint.txt").read_text().strip()
    cache = DecisionCache(CACHE, "", checkpoints)
    try:
        for path in sorted((OUT / "development/draw").glob("match-*.json")):
            game = load_match(path)
            game["features"]["outlet_clock"] = model
            for i, row in enumerate(game["decisions"]):
                cue = briefing(game, i)
                if cue:
                    examples.append(dict(seed=game["seed"], tick=i, prompt=cue[0], old=row["reply"]))
        prompts = sorted({r["prompt"] for r in examples})
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = {(m, p):pool.submit(cache.choose, p, s) for m, s in systems.items() for p in prompts}
            answers = {key:j.result() for key, j in jobs.items()}
        counts = Counter()
        for r in examples:
            r["new"] = {m:answers[m,r["prompt"]] for m in systems}
            counts.update(m for m, k in r["new"].items() if k == "p" and k != r["old"])
        save(FOLDER / "same-positions.json", dict(changed_to_pass=counts, examples=examples))
        print("same positions", len(examples), counts, flush=True)
        return max(systems, key=lambda m:counts[m]) if any(counts.values()) else None
    finally:
        cache.db.close()


def evaluate(stage, name, seeds, cfg):
    features = json.loads((OUT / "confirmation/draw/features.json").read_text())
    if name != "draw":
        features["outlet_clock"] = cfg
    scores, counts = [], Counter()
    for g in fixtures(FOLDER / stage / name, features, seeds):
        scores.append(g["score"])
        if name == "draw":
            continue
        for i, r in enumerate(g["decisions"]):
            if cue := briefing(g, i):
                assert r["reply"] in cue[1]
                counts["warned"] += 1
                if r["reply"] == "p":
                    counts["early_pass"] += 1
                    receipt(g["decisions"], i, counts, cue[2]["target"])
    return dict(**score_totals(scores), selections=counts)


if __name__ == "__main__":
    model = json.loads((FOLDER / "model.json").read_text())
    assert model["passed"]
    cfg = {k:model[k] for k in ("delay", "pace")}
    systems = {"factual":SYSTEM}
    for m in ("astra", "fable"):
        guide = (FOLDER / "coaching" / f"{m}.txt").read_text().strip()
        systems[m] = system_prompt(12, SCENARIO, 1, guide) + "\n" + SWITCH_RULES + MENU_SUFFIX
    seeds = dict(development=list(range(13215,13227)), confirmation=list(range(13227,13267)))
    save(FOLDER / "match-design.json", dict(seeds=seeds, systems=systems, method=(
         "Use the first prompt with the largest increase in early passes on development warning positions. "
         "Compare with the otherwise identical delayed player on independent full matches. Advance if wins, "
         "clean wins and concessions are at least as good with an improvement in clean wins or concessions, "
         "at least 90% of goals scored and a verified early pass to the intended teammate.")))
    chosen = probe(cfg, systems)
    if chosen:
        cfg["system"] = systems[chosen]
        for stage, group in seeds.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {m:pool.submit(evaluate, stage, m, group, cfg) for m in ("draw", chosen)}
                results = {m:j.result() for m,j in jobs.items()}
            save(FOLDER / (stage + ".json"), results)
            print(stage, results, flush=True)
            a, b = results[chosen], results["draw"]
            if not (a["wins"] >= b["wins"] and a["clean_wins"] >= b["clean_wins"] and
                    a["goals_against"] <= b["goals_against"] and a["goals_for"] >= .9*b["goals_for"]
                    and (a["clean_wins"] > b["clean_wins"] or a["goals_against"] < b["goals_against"])
                    and a["selections"]["intended_receiver"]):
                save(FOLDER / "decision.json", dict(stopped=stage, coach=chosen))
                break
        else:
            folder, result = qualification(FOLDER / "confirmation" / chosen, "medium")
            audit(folder, OUT / "confirmation/draw", "paired-delayed-pass")
            save(FOLDER / "decision.json", dict(qualification=str(folder), coach=chosen))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder, "hard")
    else:
        save(FOLDER / "decision.json", dict(stopped="same-position probe"))
