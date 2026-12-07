"""Learn a compact goalward-turn ranking on separate archived Hard games, then test it on held-out seeds."""
from collections import defaultdict
from hashlib import sha256
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from check_native_exits_from_two_own_goals import exit_for
from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, identity, read, signature, verified_game
from match_store import save
from shot_preparation import metres
from study_second_defender import LEDGER
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT, engine


OUT = PARENT / "learned-goalward-exits"


def sources():
    prior = read(PARENT / "goalward-kick-replays" / "design.json")["fixtures"]
    exclude = {s for fixtures in prior.values() for s in fixtures}
    for path in TRIALS.glob("*/design.json"):
        design = read(path)
        exclude.update(s for k in ("screen", "confirmation", "reliability") for block in design.get(k, []) for s in block)
    player = identity(PARENT / "players/current")
    matches = {}
    for proof in sorted(LEDGER.rglob("verified-decisions.json")):
        folder = proof.parent
        features = folder / "features.json"
        if not features.is_file() or signature(features) != player["features.json"] or identity(folder) != player:
            continue
        for row in read(proof):
            s = row["seed"]
            if s not in exclude and row["verified_decisions"] == 3001:
                matches.setdefault(s, folder / f"match-{s}.json")
    order = sorted(matches, key=lambda s: sha256(f"goalward exit value v1 {s}".encode()).digest())
    check(len(order) >= 160, "Need distinct archived incumbent fixtures")
    return {g: [str(matches[s]) for s in indices] for g, indices in [("train", order[:100]), ("held", order[100:160])]}


def conditions(s, button):
    b = metres(s["ball"])
    v = metres(s["ours_direction"][s["active"]])
    goal_line = b[1] + (b[0]+54.4) * v[1] / max(.01, -v[0])
    near = min(dist(b, metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    return {"keep": False, "turn": True, "shot": button == "s", "loft": button == "h",
            "near goal": b[0]+54.4 <= 12, "fast backward run": v[0] < -.5,
            "room to turn": near >= 3, "run aimed between posts": abs(goal_line) <= 3.66}


def score(samples, name):
    turns = scored = conceded = possession = 0
    for r, flags in samples:
        pick = flags[name]
        returns = r["candidate" if pick else "usual"]
        turns += int(pick)
        scored += returns["goals_for"]
        conceded += returns["goals_against"]
        possession += returns["our_possession_ticks"]
    return dict(cases=len(samples), turns=turns, goals_for=scored, goals_against=conceded, possession_ticks=possession)


def main():
    OUT.mkdir(exist_ok=True)
    design = OUT / "design.json"
    if not design.exists():
        frozen_json(design, dict(fixtures=sources(), method="Use 100 independent archived Hard incumbent fixtures for "
            "selection and 60 different ones for a held-out test. Exclude both prior momentum replay sets and every "
            "full-match suite seed. Compare eight fixed rules decided from the initial position. Keep rules with at "
            "least 12 turns on training, plus the original policy. Maximize eight-second goal difference, then minimize "
            "concessions, then maximize controlled possession time. A held-out improvement needs three changed decisions, "
            "fewer goals conceded and no fewer goals scored. Measure native returns for both plays. These are action "
            "labels for coaching, with the original hosted policy choosing all other buttons."))
    spec = read(design)
    reports = {}
    for phase in ("train", "held"):
        groups = defaultdict(list)
        for v in spec["fixtures"][phase]:
            p = Path(v)
            groups[p.parent].append(p)
        samples = []
        for folder, paths in groups.items():
            cache = cached_player(folder)
            try:
                records = collect(paths, phase, cache, OUT, __file__)
            finally:
                cache.db.close()
                for c in cache.specialists.values():
                    c.db.close()
            per_seed = defaultdict(list)
            for r in records:
                per_seed[r["seed"]].append(r)
            for seed, rs in per_seed.items():
                game = verified_game(folder, seed)
                samples.extend((r, conditions(game["decisions"][r["tick"]]["state"], r["initial"])) for r in rs)
        if phase == "train":
            cols = list(samples[0][1])
            trained = {k:score(samples,k) for k in cols}
            allowed = [k for k in cols if k=="keep" or trained[k]["turns"]>=12]
            chosen = max(allowed, key=lambda k:(trained[k]["goals_for"]-trained[k]["goals_against"],
                                                 -trained[k]["goals_against"], trained[k]["possession_ticks"]))
            frozen_json(OUT / "ranking.json", dict(selected=chosen, training=trained))
        chosen = read(OUT / "ranking.json")["selected"]
        result = dict(selected=chosen, original=score(samples,"keep"), candidate=score(samples,chosen))
        reports[phase] = result
        save(OUT / "results.json", reports)
        print(phase, result, flush=True)
    a,b = reports["held"]["original"], reports["held"]["candidate"]
    save(OUT / "decision.json", dict(advance=b["turns"]>=3 and b["goals_against"]<a["goals_against"] and b["goals_for"]>=a["goals_for"]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], OUT, select_kick=exit_for("diagonally-upfield"))
    else:
        main()
