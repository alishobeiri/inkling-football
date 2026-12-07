"""Compare the spatial-risk defensive cue in full paired medium fixtures on unused seeds."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_new_qualifications import audit
from field_value_defense import approach, NX, NY
from match_analysis import score_totals
from match_store import load_match, save
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import CACHE, fixtures, qualification, twenty_clean_wins

OUT = ROOT/"runs/field-value-policy"
SOURCE = ROOT/"runs/staged-reliability/medium/20261203T024811016895Z"
GROUPS = dict(development=list(range(14955,14975)), confirmation=list(range(14975,15015)))
SYSTEM = ("You control @. Defend the left goal. Show the attacker down the wing when the inside route offers "
          "a better scoring chance. Meet their next touch if you can win the ball safely. Use one listed button."+MENU_SUFFIX)


def config():
    grid = [None] * (NX*NY)
    with (ROOT/"runs/action-goal-values/field-values.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["difficulty"]=="medium" and row["possession"]=="opponent_carrier":
                assert int(row["seeds"])>=5 and int(row["decisions"])>=30
                grid[int(row["cell"])] = float(row["concede_pct"])
    assert all(x is not None for x in grid)
    return dict(system=SYSTEM,opponent_concede_pct=grid)


def measure(game, cfg):
    count = Counter()
    rows = game["decisions"]
    last = -100
    for i, row in enumerate(rows):
        route = approach(row["state"], cfg["opponent_concede_pct"])
        if route is None:
            continue
        count.update(cues=1,inside_chosen=int(row["reply"]==route[0]),direct_chosen=int(row["reply"]==route[1]))
        if i-last<100:
            continue
        last = i
        count["nonoverlapping_starts"] += 1
        deadline = min(len(rows), i+100)
        end = rows[deadline]["state"] if deadline<len(rows) else game["final_state"]
        count["conceded_within_10s"] += int(end["score"][1]>row["state"]["score"][1])
    return count


def compare(stage):
    cfg = config()
    results = {}
    for arm in ("usual","inside"):
        scores = []
        counts = Counter()
        for seed in GROUPS[stage]:
            game = load_match(OUT/stage/arm/f"match-{seed}.json")
            assert game["seed"]==seed and game["finished"] and len(game["decisions"])==game["frames"]==3001
            scores.append(game["score"])
            counts.update(measure(game, cfg))
        results[arm] = dict(**score_totals(scores), choices=counts, scores=scores)
    a,b = results["inside"],results["usual"]
    passed = (a["choices"]["inside_chosen"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
              and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.90*b["goals_for"]
              and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
    save(OUT/(stage+".json"), dict(results=results,passed=passed))
    print(stage,results,passed,flush=True)
    return passed


def play(stage, arm):
    features = json.loads((SOURCE/"features.json").read_text())
    if arm=="inside":
        features["field_value_defense"] = config()
    for _ in fixtures(OUT/stage/arm,features,GROUPS[stage]):
        pass


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["design","archive","development","confirmation","qualify"])
    parser.add_argument("arm", nargs="?", choices=["usual","inside","compare","paired"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage=="design":
        save(OUT/"design.json",dict(source=str(SOURCE),medium_seeds=GROUPS,system=SYSTEM,
             model="Opponent-carrier P(conceding within 100 ticks) across the previously frozen 16 by 9 medium grid. Compare two potential routes ending at equal depth.",
             gate="No fewer wins or clean wins, no more goals against and retain at least 90% of goals for. Require better clean wins or goals against in both 20 development and 40 confirmation games. Fresh medium qualification is 20 clean wins."))
    elif args.stage=="archive":
        count=Counter()
        for p in sorted(SOURCE.glob("match-*.json")):
            count.update(measure(load_match(p), config()))
        save(OUT/"archive-exposures.json",count)
        print(count)
    elif args.stage=="qualify":
        assert json.loads((OUT/"confirmation.json").read_text())["passed"]
        folder, result = qualification(OUT/"confirmation/inside","medium")
        audit(folder,SOURCE,"paired-usual")
        save(OUT/"qualification.json",dict(folder=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
    elif args.arm=="compare":
        compare(args.stage)
    else:
        assert args.arm
        if args.stage=="confirmation":
            assert json.loads((OUT/"development.json").read_text())["passed"]
        if args.arm=="paired":
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda arm: play(args.stage,arm), ("usual","inside")))
            compare(args.stage)
        else:
            play(args.stage,args.arm)
