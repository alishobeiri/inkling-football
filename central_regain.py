"""Give the controlled defender a first-touch choice when recovering the ball in central traffic."""
from math import dist

from passing_targets import held_key
from phase_controls import keys_for, options
from protected_pass import support, turn
from sampling_protocol import displayed_keys
from tactical_context import direction, xy

SCALE = 54.4


def regain(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (not i or not n or s["mode"] != "normal" or s["possession"] != [0,n]
            or s["ball"][0] >= 0 or abs(xy(s["ball"])[1])*SCALE > 20.16):
        return None
    for j in range(i-1, max(-1,i-51), -1):
        prev = rows[j]["state"]
        if prev["score"] != s["score"] or prev["mode"] != "normal" or prev["possession"][0] == 0:
            return None
        if prev["possession"][0] == 1:
            break
    else:
        return None
    me = xy(s["ours"][n])
    gap, rival = min((dist(me,xy(q))*SCALE, k) for k,(q,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on)
    if gap > 3:
        return None
    touch = turn(s)
    if touch is None:
        return None
    outlet = support(s, rows[i-1]["state"])
    return dict(touch=touch, opponent=rival, gap=gap, bearing=direction(xy(s["theirs"][rival]),me),
                target=outlet[2] if outlet and outlet[2] else None, aim=outlet[1] if outlet and outlet[2] else None)


def briefing(game, i):
    from player_context import messages_at
    rows = game["decisions"]
    s = rows[i]["state"]
    n = s["active"]
    if not i or not n or s["mode"] != "normal" or s["possession"] != [0,n]:
        return None
    start = i
    while start:
        prev = rows[start-1]["state"]
        if prev["score"] != s["score"] or prev["mode"] != "normal" or prev["possession"] != [0,n]:
            break
        if i-start >= 6 or prev["active"] != n:
            return None
        start -= 1
    facts = regain(rows, start)
    if not facts:
        return None
    touch, aim, target = facts["touch"], facts["aim"], facts["target"]
    controls = keys_for(*options(game["features"]))
    if start == i:
        features = game["features"].copy()
        del features["central_regain"]
        usual = messages_at(dict(game,features=features),i)[-1]["content"]
        labels = {k:controls[k].replace("_"," ") for k in displayed_keys(usual,controls)}
        labels[touch] = "take the first touch "+controls[touch].replace("_"," ")+" into space"
        if target is not None:
            labels["p"] = f"short pass to #{target}"
            coords = s["ours"][target][0] - s["ours"][n][0]
            where = "behind" if coords*SCALE < -3 else "ahead" if coords*SCALE > 3 else "square"
            pass_read = f"#{target} is {where} with room and an open short passing lane."
        else:
            pass_read = "The short outfield options are covered."
        labels["5"] = "keep current movement"
        order = list(labels)
        if (n+s["steps_left"])%2:
            order.reverse()
        side = controls[facts["bearing"]].replace("_"," ") if facts["bearing"] != "5" else "right on you"
        observation = (f"You just regained the ball in a central area in our half. Their #{facts['opponent']} "
                       f"is {facts['gap']:.1f} m away ({side}). {pass_read} "
                       + " | ".join(f"{k}={labels[k]}" for k in order))
        return observation, tuple(order), "first", facts
    chosen = rows[start]["reply"]
    if chosen == "p" and target is not None:
        follow = aim
    elif chosen == touch and i-start < 3:
        follow = touch
    else:
        return None
    for t in range(start+1,i+1):
        key = "5" if held_key(rows[t]["state"]) == follow else follow
        if t == i:
            label = "keep the pass aimed at" if chosen == "p" else "continue the touch"
            target_name = f" #{target}" if chosen == "p" else " into space"
            other = "x" if key == "5" else "5"
            alternative = "release direction" if other == "x" else "keep current movement"
            return f"{key}={label}{target_name} | {other}={alternative}", (key,other), "follow", facts
        if rows[t].get("reply") != key:
            return None


def messages(game, i):
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["central_regain"]["system"]),
                dict(role="user",content=cue[0])]
