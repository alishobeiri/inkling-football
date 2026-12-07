"""Check what actually happens after a defender's pass whose estimated receiver is the keeper."""
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from match_store import load_match, save
from passing_targets import held_key, receiver_on_heading, receivers


def passes(game):
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    seen = set()
    possession = 0
    for i, row in enumerate(rows):
        s = row["state"]
        side, shirt = s["possession"]
        if side == 1 or s["mode"] != "normal":
            possession = i + 1
        if (s["mode"] != "normal" or side != 0 or shirt != s["active"] or not shirt
                or (possession, shirt) in seen or s["ball"][0] >= 0 or row["reply"] not in ("h", "l")):
            continue
        heading = held_key(s)
        if heading not in ("4", "7", "1"):
            continue
        x, y, targets = receivers(s, states[i - 1] if i else None)
        target, _, _ = receiver_on_heading(x, y, targets, heading, .44 if row["reply"] == "h" else .38)
        if target:
            continue
        seen.add((possession, shirt))
        outcome = "unresolved"
        for nxt in states[i+1:i+66]:
            team, owner = nxt["possession"]
            if nxt["score"][1] > s["score"][1]:
                outcome = "conceded_before_next_recorded_owner"
            elif nxt["mode"] != "normal" or nxt["score"] != s["score"]:
                outcome = "restart"
            elif team == 1:
                outcome = "opponent"
            elif team == 0 and owner != shirt:
                outcome = "keeper" if owner == 0 else "outfielder"
            else:
                continue
            break
        yield dict(seed=game["seed"], tick=i, shirt=shirt, button=row["reply"], outcome=outcome)


def main():
    risk = ROOT / "runs/tinker-imitation/concession-risk"
    folders = {"latest_twenty": ROOT / "runs/staged-reliability/medium/20261202T075929313817Z",
               "earlier_forty": risk / "clearance-heading/confirmation/usual"}
    result = {}
    for name, folder in folders.items():
        events = [case for path in sorted(folder.glob("match-*.json")) for case in passes(load_match(path))]
        result[name] = dict(cases=events, outcomes=Counter(e["outcome"] for e in events))
        print(name, len(events), result[name]["outcomes"], flush=True)
    save(risk / "keeper-backpass/observed-receivers.json", result)


if __name__ == "__main__":
    main()
