"""Evaluate two movement cues using the same first-button forks and held-out seeds."""
from collections import Counter,defaultdict
import json
import sys

from match_store import save,load_match
from test_turnover_value_pairs import OUT
from turnover_heading import margin,route

MODES=("win_ball","stay_goal_side")


def totals(group):
    paths=json.loads((OUT/"design.json").read_text())["groups"][group]
    result=defaultdict(Counter)
    for path in paths:
        from pathlib import Path
        p=Path(path)
        rows=load_match(p)["decisions"]
        data=json.loads((OUT/group/p.name.replace("match-","seed-")).read_text())["records"]
        per=defaultdict(Counter)
        for r in data:
            f=margin(rows[r["tick"]]["state"],r["base"],r["other"])
            for name in MODES:
                if not route(f,name):continue
                a,b=r["other_goals"],r["base_goals"]
                per[name].update(n=1,other_for=a[0],other_against=a[1],base_for=b[0],base_against=b[1],
                                 introduced=int(a[1]>b[1]),prevented=int(a[1]<b[1]))
        for name,stat in per.items():
            result[name].update(stat)
            result[name]["seeds"]+=1
    return dict(result)


if __name__=="__main__":
    if sys.argv[1]=="design":
        save(OUT/"geometry-design.json",dict(modes=MODES,
            scope="Same matched first-button replays used for spatial action ranks. If the active defender is near the projected loose ball or carrier in three ticks, compare the two one-metre commanded steps from a momentum-adjusted origin. Inspect moving toward the ball and protecting a point two metres goal-side. Freeze both before examining any branch outcomes.",
            gate="Select one on 60 development fixtures only if it prevents more goal windows than it creates, holds or improves net goal difference and has at least 30 paired decisions. Pick fewer concessions, then better goal difference. Confirm this same rule on the separate 40 before testing a player prompt in full matches."))
    else:
        group=sys.argv[1]
        result=totals(group)
        save(OUT/("geometry-"+group+".json"),result)
        print(result)
