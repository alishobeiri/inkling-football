"""Score observed open-play passes when a different teammate takes possession."""
from collections import Counter
from itertools import chain

PASS_ACTIONS = {"short_pass", "long_pass", "high_pass"}
FORWARD_DISTANCE = .10
RETURN_DISTANCE = .05
RETURN_TICKS = 32


def passing_stats(game, *, track_retention=False):
    tally = Counter()
    credited = set()
    pending = last = None
    loose_since_kick = False
    previous_score = None
    completions = []
    terminal = {"frame": game["frames"], "state": game["final_state"]}
    for index, row in enumerate(chain(game["decisions"], (terminal,))):
        frame, state = row["frame"], row["state"]
        side, owner = state["possession"]
        changed_score = previous_score is not None and state["score"] != previous_score
        previous_score = state["score"]
        if state["mode"] != "normal" or changed_score or side == 1:
            if pending:
                tally["intercepted" if side == 1 and not changed_score and state["mode"] == "normal" else "unresolved"] += 1
            pending = last = None
            credited.clear()
            continue
        if pending:
            passer, start, origin = pending
            if frame-start > 40:
                tally["unresolved"] += 1
                pending = last = None
            elif side == 0 and owner != passer:
                end = state["ball"][0]
                if track_retention:
                    distance = (end-origin)*54.4
                    direction = "backward" if distance < -3 else "forward" if distance > 3 else "square"
                    completions.append((index,direction))
                forward = end-origin >= FORWARD_DISTANCE
                one_two = bool(last and last[0] == owner and last[1] == passer and
                               frame-last[2] <= RETURN_TICKS and end-last[3] >= RETURN_DISTANCE)
                tally["completed"] += 1
                tally["progressive"] += forward
                tally["advancing_one_twos"] += one_two
                if owner not in credited:
                    tally["points"] += 1 + int(forward) + int(one_two)
                    credited.add(owner)
                last = (passer, owner, start, origin)
                pending = None
            elif side == 0 and (loose_since_kick or row.get("action") == "shot"):
                tally["unresolved"] += 1
                pending = last = None
            elif side == -1:
                loose_since_kick = True
        if side == 0 and row.get("action") == "shot":
            last = None
        if (pending is None and side == 0 and owner == state["active"]
                and row.get("action") in PASS_ACTIONS):
            pending = (owner, frame, state["ball"][0])
            loose_since_kick = False
            tally["attempts"] += 1
    if pending:
        tally["unresolved"] += 1
    fields = ("attempts","completed","intercepted","unresolved","progressive","advancing_one_twos","points")
    assert tally["attempts"] == tally["completed"] + tally["intercepted"] + tally["unresolved"]
    totals = {k:tally[k] for k in fields}
    if track_retention:
        totals["after_receipt"] = retained_after_receipt(game,terminal,completions)
    return totals


def retained_after_receipt(game, terminal, completions):
    """Track continuous observed possession from each completed pass, grouping by longitudinal travel."""
    rows = [*game["decisions"], terminal]
    result = {name:Counter(completed=0,observed_2s=0,retained_2s=0,observed_5s=0,retained_5s=0)
              for name in ("backward","square","forward")}
    for start,direction in completions:
        c = result[direction]
        c["completed"] += 1
        first = rows[start]
        for seconds in (2,5):
            horizon = first["frame"] + 10*seconds
            if horizon > game["frames"]:
                continue
            for j in range(start+1,len(rows)):
                r = rows[j]
                s = r["state"]
                if s["mode"]!="normal" or s["score"]!=first["state"]["score"] or s["possession"][0]==1:
                    c[f"observed_{seconds}s"] += 1
                    break
                if r["frame"]>=horizon and s["possession"][0]==0:
                    c[f"observed_{seconds}s"] += 1
                    c[f"retained_{seconds}s"] += 1
                    break
            # A ball still loose at full time has no known next controller.
    return {name:dict(counts) for name,counts in result.items()}
