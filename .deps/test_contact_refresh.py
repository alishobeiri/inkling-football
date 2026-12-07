"""Compare defender-specific reminders and scoreless contact advice on full hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import shutil
import subprocess

from collect_hard_defense_rl import OUT as LEDGER
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from match_analysis import score_totals
from match_store import load_match, save
from measure_opening_goal_outcomes import event
from play_first_touch_context import eligible
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare

OUT = LEDGER / "first-touch-refresh"
STAGES = {"screen": 19225, "repeat": 19265}
ARMS = ("current", "new_defender", "level_score")
FILES = ("features.json", "sampler-checkpoint.txt", "tactics.txt")


def read(path):
    return json.loads(path.read_text())


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "design.json"
    incumbent = read(manifest)["incumbent"] if manifest.exists() else read(LEDGER / "selection.json")["player"]
    base = LEDGER / incumbent
    profiles = {"current": base}
    for name in ARMS[1:]:
        dest = OUT / "players" / name
        dest.mkdir(exist_ok=True, parents=True)
        features = read(base / FILES[0])
        cfg = features["lead_contact"]
        if name == "new_defender":
            cfg["refresh_on_switch"] = True
        else:
            cfg["include_scoreless"] = True
            assert "protect a clean lead" in cfg["system"]
            cfg["scoreless_system"] = cfg["system"].replace("protect a clean lead", "defend a 0-0 score")
        frozen_json(dest / FILES[0], features)
        for filename in FILES[1:]:
            if not (dest / filename).exists():
                shutil.copyfile(base / filename, dest / filename)
            assert file_hash(base / filename) == file_hash(dest / filename)
        profiles[name] = dest
    frozen_json(manifest, dict(incumbent=incumbent, players={k: file_hash(v / FILES[0]) for k, v in profiles.items()},
        stages={name: list(range(start, start+40)) for name, start in STAGES.items()},
        arms={"new_defender": "Only suppress repeat first-touch menus for the same controlled shirt over 17 ticks.",
              "level_score": "Also give the same contact-then-exit read at 0-0. Keep existing cooldown and leading prompt."},
        criterion="On 40 fresh hard fixtures require verified changed actions, wins and clean wins at least level, goals conceded at most level, goals scored at least 95 percent of control and a strict improvement in conceded goals or clean wins. Rank eligible arms by clean wins, fewest goals allowed, wins and goals scored. Independently repeat the selected arm on 40 fresh paired fixtures with the same requirements."))
    return profiles


def play_group(profile, arm, group, seeds):
    folder = OUT / group / arm
    summary = play(folder, "hard", "usual", seeds, "frozen", None, None, None, profile)
    subprocess.run([str(ROOT / ".football/bin/python"), str(ROOT / ".deps/play_hard_defense_rl.py"),
                    "--verify", str(folder)], check=True)
    verified = read(folder / "verified-decisions.json")
    assert sorted(r["seed"] for r in verified) == seeds and all(r["verified_decisions"] == 3001 for r in verified)
    print(group, arm, score_totals(summary["scores"]), flush=True)


def exposures(game):
    counts = Counter()
    rows = game["decisions"]
    for i, row in enumerate(rows):
        tag = row.get("lead_contact")
        if not tag:
            continue
        state = row["state"]
        assert state["score"][1] == 0 and row["reply"] in tag["options"]
        recent = [old["state"]["active"] for old in rows[max(0, i-17):i] if old.get("lead_contact")]
        if recent:
            assert state["active"] not in recent and game["features"]["lead_contact"]["refresh_on_switch"]
            kind = "fresh_shirt"
        elif state["score"][0] == 0:
            assert game["features"]["lead_contact"]["include_scoreless"]
            kind = "at_zero"
        else:
            kind = "regular"
        counts[kind] += 1
        counts[kind+"_changed"] += row["reply"] != tag["original"]
    return counts


def run_stage(stage, arms, profiles):
    start = STAGES[stage]
    cohorts = {stage+"-a": list(range(start, start+20)), stage+"-b": list(range(start+20, start+40))}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(play_group, profiles[a], a, name, ss) for name, ss in cohorts.items() for a in arms]
        for job in as_completed(futures):
            job.result()
    stats, scores, counts, openings, passes = {}, {}, {}, {}, {}
    for arm in arms:
        scores[arm], counts[arm], openings[arm], passes[arm] = [], Counter(), Counter(), Counter()
        for name, seeds in cohorts.items():
            folder = OUT / name / arm
            summary = read(folder / "summary.json")
            passes[arm].update(summary["passing"])
            for seed, score in zip(seeds, summary["scores"], strict=True):
                game = load_match(folder / f"match-{seed}.json")
                assert game["score"] == score and game["seed"] == seed
                scores[arm].append(score)
                counts[arm].update(exposures(game))
                openings[arm][event(game)["first"]] += 1
        stats[arm] = score_totals(scores[arm])
    extra = {"new_defender": "fresh_shirt_changed", "level_score": "at_zero_changed"}
    candidates = [a for a in arms[1:] if counts[a][extra[a]] and eligible(stats[a], stats["current"])]
    selected = max(candidates, key=lambda a: (stats[a]["clean_wins"], -stats[a]["goals_against"],
                                               stats[a]["wins"], stats[a]["goals_for"])) if candidates else None
    report = dict(totals=stats, scores=scores, usage=counts, first_goals=openings, passing=passes, selected=selected,
                  paired={a: compare({"usual": scores["current"], "trained": scores[a]}, "usual") for a in arms[1:]})
    frozen_json(OUT / (stage+".json"), report)
    return report


def main():
    profiles = prepare()
    screen = run_stage("screen", ARMS, profiles)
    chosen = screen["selected"]
    repeat = run_stage("repeat", ("current", chosen), profiles) if chosen else None
    promoted = bool(repeat and repeat["selected"] == chosen)
    result = dict(screen=screen["totals"], repeat=repeat["totals"] if repeat else None, promoted=promoted,
                  selected=chosen if promoted else "current")
    current = read(LEDGER / "selection.json")
    selected = profiles[result["selected"]]
    assert current["player"] in {str(profiles["current"].relative_to(LEDGER)), str(selected.relative_to(LEDGER))}
    if promoted:
        current.update(selected=chosen, player=str(selected.relative_to(LEDGER)),
                       feature_sha256=file_hash(selected / "features.json"),
                       prior_player=str(profiles["current"].relative_to(LEDGER)),
                       paired_report="first-touch-refresh/decision.json",
                       reason="Improved full hard-match outcomes in two independent sets of forty paired seeds.")
    current.update(latest_assessment="first-touch-refresh/decision.json")
    frozen_json(OUT / "decision.json", result)
    save(LEDGER / "selection.json", current)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
