"""Compare first steps on matched medium fixtures and locate them in actual scoring possessions."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from audit_attack_origins import origins
from audit_turnover_steps import events, metres, totals
from match_store import load_match, save


def review(folder, seeds):
    turnovers = []
    goals = []
    for number, seed in enumerate(seeds, 1):
        game = load_match(folder / f"match-{seed}.json")
        rows = game["decisions"]
        states = [r["state"] for r in rows] + [game["final_state"]]
        assert game["finished"] and len(rows) == 3001
        cases = {c["tick"]: c for c in events(game)}
        turnovers.extend(cases.values())
        phases, conceded = origins(game)
        scoring = {c["goal_tick"]: c for c in phases if c["goals"]}
        ticks = [t for t in range(1, len(states)) if states[t]["score"][1] > states[t-1]["score"][1]]
        assert len(ticks) == conceded == game["score"][1]
        for tick in ticks:
            phase = scoring.get(tick)
            first = cases.get(phase["tick"]) if phase else None
            trace = []
            for t in range(max(0, tick-120), tick):
                s = states[t]
                if s["score"] != states[tick-1]["score"] or s["mode"] != "normal":
                    trace.clear()
                elif s["possession"][0] != -1:
                    trace.append((t, tuple(s["possession"])))
            owners = []
            for (side, shirt), obs in groupby(trace, key=lambda v: v[1]):
                pos = list(obs)
                owners.append(dict(side=side, shirt=shirt, first=pos[0][0], last=pos[-1][0]))
            if owners:
                final = owners[-1]
                x, y = metres(states[final["last"]]["ball"])
                label = f"{'Their' if final['side'] else 'Our'} #{final['shirt']}"
                depth = round(54.4+x)
                location = ("just beyond our goal line" if depth < 0 else "on our goal line"
                            if depth == 0 else f"{depth} m from our goal line")
                span = final["last"] - final["first"]
                start_x, start_y = metres(states[final["first"]]["ball"])
                if not final["side"]:
                    title = "A touch from our keeper" if final["shirt"] == 0 else "The ball reaches our goal line"
                elif span >= 10 and start_x-x >= 4:
                    title = f"{label} carries in from the wing" if abs(start_y)>15 else f"{label} carries toward goal"
                elif span <= 3:
                    title = f"A quick touch from {label.lower()}"
                else:
                    title = f"{label} gets the ball {'wide' if abs(y)>15 else 'in the middle'}"
                note = f"The last recorded possession belongs to {label.lower()}, {location}."
                if len(owners) > 1:
                    prev = owners[-2]
                    side = "Their" if prev["side"] else "Our"
                    note += f" {side} #{prev['shirt']} had it before."
            else:
                title = "The ball crosses the line"
                note = "The engine recorded no player in possession during this open-play sequence."
            goals.append(dict(match=number, seed=seed, tick=tick, title=title, note=note,
                              phase_origin=phase["origin"] if phase else None, opening=first, owners=owners))
    measurable = [g["opening"] for g in goals if g["opening"] and g["opening"]["stable"] and g["opening"]["gap"] >= 1]
    return dict(games=len(seeds), transitions=totals(turnovers), conceded=len(goals),
                goals_from_measurable_turnovers=len(measurable),
                goals_from_away_first_steps=sum(c["away"] for c in measurable), goals=goals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    folder = args.run.resolve()
    frozen = json.loads((folder / "frozen.json").read_text())
    assert frozen["difficulty"] == "medium"
    seeds = frozen["seeds"]
    assert len(set(seeds)) == 20
    out = folder / "goal-review"
    out.mkdir(exist_ok=True)
    current = review(folder, seeds)
    assert current["conceded"] == json.loads((folder / "result.json").read_text())["goals_against"]
    control = review(folder / "paired-passing-control", seeds)
    save(out / "transition-comparison.json", dict(
        definition="Same controlled outfielder for the first 0.3 s after a turnover, initially at least 1 m from the ball. "
        "Away means over 0.25 m of displacement away from the turnover spot. Goals are linked only through an "
        "unbroken opposing possession. Different actions can change which turnovers occur.", current=current, control=control))
    for name, result in (("current",current), ("previous",control)):
        counts = result["transitions"]
        print(folder.name, name, counts["away"], counts["eligible"], "goals following measurable turnovers",
              result["goals_from_away_first_steps"], result["goals_from_measurable_turnovers"], flush=True)
    if args.video:
        import review_qualification_goals as reel
        reel.RUN, reel.OUT = folder, out
        reel.NOTES = {(g["match"],g["tick"]): (g["title"],g["note"]) for g in current["goals"]}
        reel.main()


if __name__ == "__main__":
    main()
