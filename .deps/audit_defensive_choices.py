"""Locate actionable pressure and runner-tracking opportunities before each opposing goal."""
from collections import Counter
import json
from math import dist
from pathlib import Path
import sys

from audit_attack_origins import origins
from defensive_intent import high_trap, trap_trigger
from guard_receiver import ranked_targets
from mark_or_press import read
from match_store import load_match, save
from tactical_context import xy
from test_circulation import OUT


def scoring_attacks(g):
    phases, goals = origins(g)
    rows = g["decisions"] + [dict(state=g["final_state"])]
    credited = {p["goal_tick"]:p for p in phases if p["goals"]}
    for i in range(1,len(rows)):
        if i in credited or rows[i]["state"]["score"][1] == rows[i-1]["state"]["score"][1]:
            continue
        # A goalkeeper can register a touch behind the line one tick before the score changes.
        # Locate the shooting possession only if every subsequent owned touch is that keeper touch.
        for j in range(i-1,max(-1,i-31),-1):
            s = rows[j]["state"]
            if s["mode"] != "normal":
                break
            side, owner = s["possession"]
            if side == -1 or (side == 0 and owner == 0 and s["ball"][0] < -1):
                continue
            if side == 1:
                phase = next((p for p in reversed(phases) if p["tick"] <= j), None)
                if phase:
                    credited[i] = dict(phase, goal_tick=i, goals=1, keeper_touch_behind_line=True)
            break
    return [credited[i] for i in sorted(credited)], goals


def inspect(g, phase):
    rows = g["decisions"]
    start, end = phase["tick"], phase["goal_tick"]
    chain = phase["receivers"]
    shirt = chain[-1]
    chances = {}
    closest = []
    controlled = []
    for i in range(start, min(end, len(rows))):
        s = rows[i]["state"]
        side, owner = s["possession"]
        if side != 1:
            continue
        n = s["active"]
        gap = dist(xy(s["ours"][n]), xy(s["ball"])) * 54.4
        rivals = read(s)
        if rivals:
            label = "mark the eventual last carrier" if rivals["runner"] == shirt else "mark a different runner"
            chances.setdefault(label, []).append(i)
        if owner != shirt and any(r["runner"] == shirt for r in ranked_targets(s, range(1,11))):
            chances.setdefault("early cover for eventual last carrier", []).append(i)
        if owner == shirt:
            closest.append((gap, i))
        if gap <= 3 and s["ball"][2] <= 1.15 and owner != 0:
            chances.setdefault("near-ball challenge", []).append(i)
        if gap <= 3 and s["ball"][2] <= 1.15 and dist(xy(s["ball"]), xy(s["theirs"][owner]))*54.4 >= 1.1:
            chances.setdefault("close exposed touch", []).append(i)
        if trap_trigger(rows, i) and high_trap(s):
            chances.setdefault("supported high press", []).append(i)
        if not controlled or controlled[-1][1] != n:
            controlled.append((i, n))
    by_kind = {k:dict(first=v[0], last=v[-1], ticks=len(v)) for k,v in chances.items()}
    return dict(seed=g["seed"], start=start, goal=end, chain=chain, defenders=controlled,
                level_at_loss=rows[start]["state"]["score"], opportunities=by_kind,
                closest_to_last_carrier=round(min(closest)[0],1) if closest else None)


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    events = []
    total = 0
    for p in sorted(path.glob("match-*.json")):
        game = load_match(p)
        phases, scored = scoring_attacks(game)
        total += scored
        events.extend(inspect(game, a) for a in phases if a["goals"])
    tally = Counter(k for event in events for k in event["opportunities"])
    save(OUT / "defensive-opportunities.json", dict(source=str(path), goals=total,
         attributed=len(events), tally=tally, events=events))
    print(total, tally)
    for e in events:
        print(e["seed"], e["chain"], e["goal"]-e["start"], e["closest_to_last_carrier"], list(e["opportunities"]))
