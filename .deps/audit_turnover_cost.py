"""Count turnovers, subsequent penalty-area entries, and scoring possessions by where we lost control."""
from collections import Counter, defaultdict
import json

from audit_defensive_choices import scoring_attacks
from audit_last_control import losses
from audit_own_half_losses import OUT
from branch_runner_or_carrier import LATEST
from match_store import load_match, save
from tactical_context import xy
from test_circulation import OUT as CIRCULATION


def cost(folder):
    total = defaultdict(Counter)
    games = []
    for path in sorted(folder.glob("match-*.json")):
        game = load_match(path)
        rows = game["decisions"] + [dict(state=game["final_state"])]
        scoring = {r["tick"] for r in scoring_attacks(game)[0]}
        metrics = defaultdict(Counter)
        for loss in losses(game):
            q = rows[loss["last_control"]]["state"]
            x,y = xy(q["ball"])
            part = "own_half" if x < 0 else "opposing_half"
            deep = "defensive_third" if x < -1/3 else "near_halfway"
            width = "central" if abs(y)*54.4 <= 20.16 else "wide"
            t = loss["lost"]
            score = rows[t]["state"]["score"]
            box = False
            for r in rows[t:]:
                s = r["state"]
                if s["score"] != score or s["mode"] != "normal" or s["possession"][0] == 0:
                    break
                a,b = xy(s["ball"])
                if s["possession"][0] == 1 and a*54.4 <= -37.9 and abs(b)*54.4 <= 20.16:
                    box = True
                    break
            labels = [part]
            if x < 0:
                labels += [width,deep,deep+"_"+width]
            for label in labels:
                metrics[label].update(losses=1, box=box, goals=t in scoring)
        games.append(dict(seed=game["seed"],score=game["score"],zones=metrics))
        for key,value in metrics.items():
            total[key].update(value)
    return dict(matches=len(games),totals=total,by_match=games)


if __name__ == "__main__":
    from pathlib import Path
    qualified = json.loads((CIRCULATION/"risky-regains/possession-pass/hosted-receiver/match-result-qualification.json").read_text())
    folders = dict(earlier_draw20=LATEST, earlier_draw40=CIRCULATION/"confirmation/draw",
                   fresh_receiver20=Path(qualified["fresh"]))
    sets = {k:cost(p) for k,p in folders.items()}
    assert sum(len(v["by_match"]) for v in sets.values()) == len({r["seed"] for v in sets.values() for r in v["by_match"]})
    save(OUT/"turnover-cost-by-location.json", sets)
    for key,group in sets.items():
        print(key,group["totals"],flush=True)
