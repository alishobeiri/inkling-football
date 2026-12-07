"""Trace own-half turnovers to goals, open-play recoveries or stoppages on full hard fixtures."""
from argparse import ArgumentParser
from collections import Counter
from math import dist
from pathlib import Path

from match_store import load_match, save
from shot_preparation import metres


def losses(game):
    rows = game["decisions"] + [dict(state=game["final_state"])]
    last_ours = None
    for tick, row in enumerate(rows[:-1]):
        state = row["state"]
        if state["score"][1]:
            break
        if state["mode"] != "normal":
            last_ours = None
            continue
        side, shirt = state["possession"]
        if side == 0:
            last_ours = tick
        if side != 1 or last_ours is None:
            continue
        end = last_ours
        last_ours = None
        start = rows[end]["state"]
        n = start["possession"][1]
        if start["ball"][0] >= 0 or (n == 0 and start["active"] != 0 and start["ball"][0] < -.89):
            continue
        if start["score"] != state["score"]:
            continue
        first = end
        while first and rows[first-1]["state"]["mode"] == "normal" and rows[first-1]["state"]["possession"] == [0, n]:
            first -= 1
        result = "ten_seconds_elapsed"
        for future in rows[tick+1:tick+101]:
            s = future["state"]
            if s["score"] != state["score"]:
                result = "conceded" if s["score"][1] > state["score"][1] else "scored"
                break
            if s["mode"] != "normal":
                result = "restart"
                break
            if s["possession"][0] == 0:
                result = "recovered"
                break
        pressure = min(dist(metres(start["ball"]), metres(p)) for p,on in zip(start["theirs"],start["theirs_active"]) if on)
        control = rows[first:end+1]
        offered = any(r.get("target_comparison",{}).get("receipt_outlet") for r in control)
        yield dict(seed=game["seed"],lost_at=tick,last_own=end,shirt=n,controlled=start["active"]==n,
                   metres_from_goal=round(54.4*(1+start["ball"][0]),1),pressure_metres=round(pressure,1),
                   last_button=rows[end]["action"],spell_ticks=end-first+1,offered=bool(offered),result=result)


def report(paths):
    events = [e for path in paths for e in losses(load_match(path))]
    groups = {}
    for e in events:
        labels = ["all", "keeper" if e["shirt"]==0 else "outfield",
                  "outlet_offered" if e["offered"] else "no_outlet_offered",
                  "within_20m" if e["metres_from_goal"]<=20 else "outside_20m",
                  "possession_at_most_0.3s" if e["spell_ticks"]<=3 else "possession_longer_than_0.3s"]
        for name in labels:
            groups.setdefault(name,Counter()).update(losses=1,conceded=e["result"]=="conceded")
    return dict(matches=len(paths),groups=groups,events=events)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    files=[p for folder in args.folders for p in sorted(folder.glob("match-*.json"))]
    if not files:
        parser.error("Each study requires completed match traces")
    result=report(files)
    save(args.output,result)
    print(result["matches"],result["groups"],flush=True)
