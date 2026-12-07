"""Rank medium development policies by full-match results and count their new native actions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from match_analysis import goal_rates, match_result_rank
from match_store import after, load_match, save

SEEDS=(*range(42,70),*range(1701,1721))
ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"runs"


def results(folder, baseline=False, seeds=SEEDS, count_actions=True):
    tally=Counter()
    scores={}
    for seed in seeds:
        src=RUNS/"tinker-football/base" if baseline and seed>=1701 else folder
        path=src/f"match-{seed}.json"
        if not path.is_file():
            return None
        g=load_match(path)
        assert g["seed"]==seed and g["finished"] and g["frames"]==3001
        us,them=g["score"]
        scores[seed]=[us,them]
        tally.update(wins=int(us>them),draws=int(us==them),losses=int(us<them),clean_sheets=int(them==0),
                     goals_against=them,goals_for=us,clean_wins=int(us>0 and them==0))
        if not count_actions:
            continue
        for i,row in enumerate(g["decisions"]):
            s=row["state"]
            if row["action"]=="switch":
                if s["possession"]==[0,s["active"]]:
                    tally["attacking_run_calls"]+=1
                else:
                    tally["switch_requests"]+=1
                    tally["switch_requests_followed_by_new_active"]+=int(after(g,i)["active"]!=s["active"])
            if row["reply"] in ("g","G","t","r"):
                tally[row["action"]]+=1
    return dict(path=str(folder.relative_to(ROOT)),scores=scores,stats=dict(tally),**goal_rates(tally))


def publish(output):
    r=RUNS/"reliability"
    baseline = r/"pressure-controls/central-clearance"
    rows=[results(baseline,baseline=True)]
    manifests = [*r.rglob("settings.json"), *(RUNS/"tinker-imitation").rglob("settings.json")]
    for meta in sorted(manifests):
        p = meta.parent
        if p == baseline or not all((p/f"match-{seed}.json").is_file() for seed in SEEDS):
            continue
        settings = json.loads(meta.read_text())
        if settings["scenario"] == "11_vs_11_stochastic" and not settings.get("render"):
            rows.append(results(p))
    rows.sort(key=lambda p:match_result_rank(p["stats"]),reverse=True)
    frontier = [p["path"] for p in rows if not any(
        q["scored_per_match"] >= p["scored_per_match"] and q["conceded_per_match"] <= p["conceded_per_match"]
        and (q["scored_per_match"] > p["scored_per_match"] or q["conceded_per_match"] < p["conceded_per_match"])
        for q in rows)]
    confirm_dir = r/"medium-confirmation"
    confirmation_seeds = json.loads((confirm_dir/"design.json").read_text())["seeds"]
    confirmed = [results(p.parent,seeds=confirmation_seeds,count_actions=False)
                 for p in sorted(confirm_dir.glob("*/settings.json"))
                 if all((p.parent/f"match-{s}.json").is_file() for s in confirmation_seeds)]
    save(output,dict(difficulty="medium",seeds=list(SEEDS),games_per_policy=len(SEEDS),
                     objectives=["increase goals scored per match","decrease goals conceded per match"],
                     ranking=["goal difference per match"],goal_trade_off_frontier=frontier,
                     selected_development_policy=rows[0]["path"],policies=rows,
                     medium_confirmation=dict(seeds=confirmation_seeds,policies=confirmed)))
    for record in rows:
        s=record["stats"]
        print(Path(record["path"]).name,s["goals_for"],s["goals_against"],f"{record['goal_difference_per_match']:+.3f}",
              f"{s['wins']}W {s['draws']}D {s['losses']}L")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    publish(a.output)
