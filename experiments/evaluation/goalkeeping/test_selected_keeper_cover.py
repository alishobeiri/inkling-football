"""Replay the selected goalkeeper's choice to hold position behind a reachable defender."""
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean
import json
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_regain_first_headings import player as reference, run
from compare_space_before_pass import engine
from evaluate_inkling import DecisionCache
from match_store import save
from selected_keeper_cover import choice, SYSTEM
from test_defender_before_keeper import OUT as PREVIOUS, archives

OUT = PREVIOUS / "selected-keeper"
MODES = ("usual", "hold")
SEEDS = {"development": list(range(18345,18365)), "confirmation":list(range(18365,18385))}


@lru_cache(maxsize=2)
def player(mode):
    base = reference("space")
    if mode == "usual":
        return base
    path = OUT / "player"
    path.mkdir(parents=True, exist_ok=True)
    fs = json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(selected_keeper=True, selected_keeper_system=SYSTEM)
    frozen_json(path/"features.json", fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (path/name).exists():
            shutil.copyfile(base/name,path/name)
        assert (path/name).read_bytes() == (base/name).read_bytes()
    return path


def sample(rows, seed):
    candidates = []
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (candidates and i-candidates[-1]<25):
            continue
        if choice(rows,i,r["reply"]):
            candidates.append(i)
    return Random(seed+8132).choice(candidates) if candidates else None


def main():
    from dotenv import load_dotenv
    paths = list(archives())
    player("hold")
    frozen_json(OUT/"design.json",dict(seeds=SEEDS, system=SYSTEM, method=
        "Take at most one randomly selected eligible start per archived game. Only shirt zero is controlled. "
        "The keeper has a forward movement or is about to start one, and a different outfielder is projected "
        "within 2.5 m of a low ball and 2 m closer than the keeper. A loose ball also requires the teammate "
        "to be at least competitive with the closest opponent. Exclude the last passer. Compare original "
        "actions and the contextual choice for thirty seconds from the exact same game state. Advance to "
        "fresh full games for four changed openings, lower mean peak keeper depth, no additional opponent goals "
        "within thirty seconds and no reduction in five-second regains. Require full-game gains in clean wins or "
        "goals against with no lost wins or clean wins, no extra concessions and 90% of scoring. Replicate before "
        "official qualification. Keep medium until twenty clean wins."))
    load_dotenv(ROOT/".env")
    cache = DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases = collect(paths,"branches",cache,OUT,__file__)
    finally:
        cache.db.close()
    report = {}
    for mode in MODES:
        arms = [c["arms"][mode] for c in cases]
        report[mode] = dict(n=len(arms), changed=sum(a["buttons"][0]!=c["arms"]["usual"]["buttons"][0]
            for a,c in zip(arms,cases)), mean_peak_m=round(mean(a["peak_keeper_depth"] for a in arms),3) if arms else None,
            regained_5s=sum(a["regain_before_restart"] is not None and a["regain_before_restart"]<=50 for a in arms),
            goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
    save(OUT/"branches.json", report)
    print(report, flush=True)
    old, new = report["usual"], report["hold"]
    if (new["changed"]<4 or new["mean_peak_m"]>=old["mean_peak_m"] or new["goals"][1]>old["goals"][1]
            or new["regained_5s"]<old["regained_5s"]):
        return
    for stage in SEEDS:
        if not run(stage, MODES, OUT, SEEDS, player):
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path, score = qualification(OUT/"confirmation/hold", "medium")
    save(OUT/"qualification.json", dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path, score = qualification(path, "hard")
        save(OUT/"hard-qualification.json", dict(path=str(path),result=score))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],sample_event=sample,output=OUT,modes=MODES,
               policy=player,phase_tag="selected_keeper",defensive_metrics=True,keeper_metrics=True)
    else:
        main()
