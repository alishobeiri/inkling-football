"""Describe when a goalkeeper can narrow the angle against an attacker through on goal."""
from math import hypot

from defensive_switch import SWITCH_RULES
from keeper_support import open_square_pass
from phase_controls import KEEPER_RULES, keys_for, options
from sampling_protocol import displayed_keys
from tactical_context import xy

SYSTEM = ("Our goal is on the left. When an attacker has a clear route and no defender can cover, "
          "the keeper can narrow the angle while @ recovers. Call the keeper back once the danger passes "
          "or the short rush has run its course. Choose one displayed button.\n" + KEEPER_RULES + "\n" + SWITCH_RULES)
M = 54.4


def exposed(rows, i):
    s = rows[i]["state"]
    team, n = s["possession"]
    if (not i or team != 1 or not n or not s["active"] or s["mode"] != "normal"
            or s["ball"][0] > -.52 or rows[i-1]["state"]["possession"] != [1, n]):
        return False
    x, y = xy(s["theirs"][n])
    if not 7 < (1+x)*M < 25 or abs(y)*M > 15:
        return False
    gx, gy = xy(s["ours"][0])
    if not 6 < hypot(x-gx, y-gy)*M < 25:
        return False
    return not any(px < x and hypot(px-x, py-y)*M < 6 for j,(p,on) in enumerate(zip(s["ours"], s["ours_active"]))
                   if j and on for px,py in [xy(p)])


def briefing(game, i):
    from player_context import messages_at
    rows = game["decisions"]
    state = rows[i]["state"]
    cfg = game["features"]["keeper_rush"]
    history = rows[max(0,i-60):i]
    previous = next((r for r in reversed(history) if r.get("reply") == "g"), None)
    held = "keeper_rush" in state["sticky"]
    if held:
        if previous and previous["state"]["steps_left"] - state["steps_left"] < cfg["duration"]:
            return None
        key = "G"
        fact = "Our goalkeeper has completed the rush."
        label = "recall the goalkeeper to cover the goal"
    else:
        if previous or not exposed(rows,i):
            return None
        if cfg["mode"] == "isolated" and open_square_pass(state):
            return None
        key = "g"
        fact = "Their attacker has a clear route to goal. No outfielder is goal-side within six metres."
        if cfg["mode"] == "isolated":
            fact += " The attacker has no open teammate for a square pass."
        label = "call the goalkeeper out to cut the shooting angle"
    fs = game["features"].copy()
    del fs["keeper_rush"]
    base = messages_at(dict(game,features=fs),i)[-1]["content"]
    labels = displayed_keys(base, keys_for(*options(fs)))
    usual = base.split("preference is ",1)[1][0] if "preference is " in base else next(iter(labels))
    labels[key] = label
    return fact+" "+" | ".join(f"{k}={v.replace('_',' ')}" for k,v in sorted(labels.items())), usual, tuple(labels)


def messages(game, i):
    from player_context import messages_at
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["keeper_rush"]["system"]),
                dict(role="user",content=cue[0])]
    fs = game["features"].copy()
    del fs["keeper_rush"]
    return messages_at(dict(game,features=fs),i)
