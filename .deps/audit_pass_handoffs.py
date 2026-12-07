"""Locate passes from our defensive third where control moved upfield but the ball stayed behind."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_attack_origins import origins
from audit_running_balls import fixtures
from audit_turnover_steps import OUT as TRANSITIONS
from match_store import load_match, save
from tactical_context import xy

OUT = TRANSITIONS / "pass-handoffs"


def openings(g):
    rows = g["decisions"]
    phases, _ = origins(g)
    phases = {r["tick"]:r for r in phases}
    for i in range(1, len(rows)-1):
        old, s = rows[i-1]["state"], rows[i]["state"]
        passer, receiver = old["active"], s["active"]
        if (old["mode"] != "normal" or s["mode"] != "normal" or s["score"] != old["score"] or
                s["ball"][0] >= -.35 or old["possession"] != [0, passer] or not passer or
                passer == receiver or s["possession"][0] == 0):
            continue
        kick = None
        for j in range(i-1, max(-1, i-10), -1):
            row = rows[j]
            st = row["state"]
            if st["active"] != passer or st["possession"] != [0, passer] or st["mode"] != "normal" or st["score"] != s["score"]:
                break
            if row["reply"] in ("p","l","h"):
                kick = row["reply"]
                break
        if kick is None:
            continue
        ball = xy(s["ball"])
        old_gap = dist(xy(s["ours"][passer]), ball)*54.4
        new_gap = dist(xy(s["ours"][receiver]), ball)*54.4
        if old_gap > 3 or new_gap < 8:
            continue
        c = dict(tick=i, passer=passer, new_shirt=receiver, old_gap=round(old_gap,2), new_gap=round(new_gap,2),
                 kick=kick, side=None, next_owner=None, delay=None, goal=None, box=False)
        for j in range(i, min(len(rows),i+31)):
            z = rows[j]["state"]
            if z["score"] != s["score"] or z["mode"] != "normal":
                break
            if z["possession"][0] != -1:
                c.update(side=z["possession"][0], next_owner=z["possession"][1], delay=j-i)
                phase = phases.get(j)
                if c["side"] == 1 and phase:
                    c.update(goal=phase["goal_tick"], box=phase["box"])
                break
        yield c


def inspect(path):
    game = load_match(path)
    return game["seed"], list(openings(game))


def main():
    OUT.mkdir(exist_ok=True)
    paths = fixtures()
    counts = Counter()
    records = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed, cases in pool.map(inspect, paths):
            for c in cases:
                records.append(dict(seed=seed, **c))
                counts["openings"] += 1
                counts["their_touch"] += c["side"] == 1
                counts["theirs_within_three_ticks"] += c["side"] == 1 and c["delay"] <= 3
                counts["our_touch"] += c["side"] == 0
                counts["box"] += c["box"]
    goals = set((r["seed"],r["goal"]) for r in records if r["goal"] is not None)
    save(OUT/"audit.json", dict(games=len(paths), counts=counts, distinct_goals=len(goals), cases=records))
    print(len(paths), counts, "goals", len(goals), flush=True)


if __name__ == "__main__":
    main()
