"""Assess possession, passing and the origins of the goals left after the first-touch change."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist
from pathlib import Path

from compare_regain_first_headings import OUT
from estimate_paired_pass_returns import effect
from match_store import load_match, save
from own_half_possessions import own_half_outcomes
from passing_reward import passing_stats
from player_context import ROLES
from player_pass_value import area
from review_loft_concessions import origin
from shot_preparation import metres


def inspect(path):
    g = load_match(path)
    rows = [*g["decisions"], dict(state=g["final_state"])]
    goals = []
    for t in range(1, len(rows)):
        if rows[t]["state"]["score"][1] <= rows[t-1]["state"]["score"][1]:
            continue
        event = origin(rows, t)
        j = event["tick"]
        s = rows[j]["state"]
        detail = dict(seed=g["seed"], goal=t, origin=event["kind"], last_control_or_restart=j)
        if "shirt" in event:
            n = event["shirt"]
            point = metres(s["ours"][n])
            nearby = min(dist(point, metres(p)) for p, on in zip(s["theirs"],s["theirs_active"]) if on)
            touch_cues = [i for i in range(max(0,j-19),j+1) if rows[i].get("target_comparison",{}).get("arrival")
                          and rows[i]["state"]["active"]==n and rows[i]["state"]["score"]==s["score"]]
            detail.update(shirt=n, role=ROLES[s["ours_roles"][n]], zone=area(point), marker_m=round(nearby,1),
                          active=s["active"]==n, last_button=rows[j].get("reply"), touch_cue_ticks=touch_cues)
        goals.append(detail)
    assert len(goals) == g["score"][1]
    gf,ga = g["score"]
    a = passing_stats(g)
    b = own_half_outcomes(g)
    totals = dict(wins=int(gf>ga), clean=int(gf>0 and ga==0), scored=gf, conceded=ga,
                  attempts=a["attempts"], completed=a["completed"], progressive=a["progressive"],
                  intercepted=a["intercepted"], own_half_visits=b["visits"],
                  controlled_exits=b["controlled_exits"], own_half_turnovers=b["turnovers"])
    return dict(seed=g["seed"], totals=totals, goals=goals)


def main():
    stages = ["development", "confirmation"]
    sources = {s: {"space":OUT/s/"space","usual":OUT/s/"usual"} for s in stages}
    official = OUT / "qualification.json"
    if official.exists() and (OUT/"official-reference/verified.json").exists():
        sources["official"] = {"space":Path(json.loads(official.read_text())["path"]), "usual":OUT/"official-reference"}
    totals = {}; games = {}
    for group, arms in sources.items():
        games[group] = {}
        for mode, folder in arms.items():
            paths = sorted(folder.glob("match-*.json"))
            assert len(paths)==20
            with ProcessPoolExecutor(max_workers=2) as pool:
                matches = list(pool.map(inspect,paths))
            games[group][mode] = matches
            counts = sum((Counter(m["totals"]) for m in matches), Counter())
            totals[group+"-"+mode] = dict(counts=counts, goal_origins=Counter(
                event["origin"] for m in matches for event in m["goals"]))
        assert [m["seed"] for m in games[group]["usual"]] == [m["seed"] for m in games[group]["space"]]
    a = [m for group in sources for m in games[group]["space"]]
    b = [m for group in sources for m in games[group]["usual"]]
    assert len({m["seed"] for m in a}) == len(a)
    effects = {metric:effect([x["totals"][metric]-y["totals"][metric] for x,y in zip(a,b,strict=True)])
               for metric in a[0]["totals"]}
    save(OUT/"match-possession-audit.json",dict(totals=totals, effects=effects, games=games))
    print(totals, flush=True)


if __name__ == "__main__":
    main()
