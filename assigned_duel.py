"""Offer a brief personal press or run with a reachable opponent during the same attack."""
from bisect import bisect_right
from math import dist
from threading import local

from mark_or_press import read
from tactical_context import xy


_schedule = local()


def latest_opening(rows, i):
    """Reconstruct the replay schedule from observed states. Cache one trajectory per thread."""
    memo = _schedule
    if (getattr(memo,"rows",None) is not rows or
        (memo.visited and memo.visited[min(i,len(memo.visited)-1)] is not rows[min(i,len(memo.visited)-1)])):
        memo.rows, memo.visited, memo.starts = rows, [], []
    for t in range(len(memo.visited), i+1):
        if (not memo.starts or t-memo.starts[-1] >= 150) and read(rows[t]["state"]):
            memo.starts.append(t)
        memo.visited.append(rows[t])
    pos = bisect_right(memo.starts,i)-1
    return memo.starts[pos] if pos >= 0 else None


def briefing(game,i):
    from phase_controls import keys_for, options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows = game["decisions"]
    s = rows[i]["state"]
    j = latest_opening(rows,i)
    if j is None or i-j > 11:
        return None
    first = rows[j]["state"]
    f = read(first)
    cfg = game["features"]["assigned_duel"]
    recommended = "press"
    if cfg["mode"] == "role":
        if not f["covered"] and f["helper"]:
            recommended = "mark"
        elif not (f["gap"] <= 3.5 and (f["covered"] or f["exposed"])):
            return None
    if i == j:
        base = game["features"].copy()
        del base["assigned_duel"]
        ordinary = messages_at(dict(game,features=base),i)[-1]["content"]
        controls = keys_for(*options(base))
        choices = {k:controls[k].replace("_"," ") for k in displayed_keys(ordinary,controls)}
        choices[f["mark"]] = f"run goal-side with their #{f['runner']}"
        choices["c"] = "press the ball carrier"
        carrier = first["possession"][1]
        cover = "a teammate covers his run" if f["covered"] else "the runner has no close goal-side cover"
        helper = "a teammate can arrive first" if f["helper"] else "@ is one of our closest defenders"
        preferred = "c" if recommended=="press" else f["mark"]
        advice = ("Comparable replays favored challenging the carrier." if recommended=="press"
                  else "There is help on the ball. Follow the runner.")
        order = list(choices)
        if (s["steps_left"]+s["active"])%2:
            order.reverse()
        return (f"Their #{carrier} has the ball within six metres. Their #{f['runner']} is running toward goal. "
                f"{cover.capitalize()}. {helper.capitalize()}. {advice} "+
                " | ".join(f"{k}={choices[k]}" for k in order), tuple(order), "opening", preferred)
    if rows[j]["reply"] == "c" and "pressure" in s["sticky"]:
        same = (s["score"]==first["score"] and s["active"]==first["active"] and s["mode"]=="normal"
                and s["possession"]==first["possession"])
        if i-j < 10 and same and dist(xy(s["ball"]),xy(s["ours"][s["active"]]))*54.4 <= 6:
            return "Still within reach. 5=continue the challenge | C=release pressure",("5","C"),"holding","5"
        return "The brief challenge is over. C=release pressure",("C",),"release","C"
    if rows[j]["reply"] != f["mark"] or i-j >= 10:
        return None
    for t in range(j+1,i+1):
        z = rows[t]["state"]
        if (z["active"] != first["active"] or z["possession"] != first["possession"]
                or z["score"] != first["score"] or z["mode"] != "normal"):
            return None
        here = read(z, runner=f["runner"])
        if not here:
            return None
        k = here["mark"]
        if t == i:
            stop = "5" if k=="x" else "x"
            alternative = "keep the current movement" if stop=="5" else "release direction"
            return f"Their #{f['runner']} still runs free. {k}=track him | {stop}={alternative}",(k,stop),"tracking",k
        if rows[t]["reply"] != k:
            return None


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["assigned_duel"]["system"]),dict(role="user",content=cue[0])]
