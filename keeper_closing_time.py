"""Identify when a rushing attacker can reach the keeper during a kick."""
from math import hypot

GUIDE = ("You control @. When @ is the goalkeeper with the ball, judge the time until a closing attacker "
         "can reach the kick. A blocked clearance can go straight back into goal. A sideways touch or a "
         "pass to a free defender can take the ball off the attacker's line. Choose one displayed button.")


def metres(vector):
    return vector[0] * 54.4, vector[1] * 83.6


def closing_threat(s):
    if s["mode"] != "normal" or s["active"] != 0 or s["possession"] != [0, 0]:
        return None
    x, y = metres(s["ball"])
    if x > -30:
        return None
    vx, vy = metres(s["ours_direction"][0])
    best = None
    for n, on in enumerate(s["theirs_active"]):
        if not on or n == 0:
            continue
        ox, oy = metres(s["theirs"][n])
        ux, uy = metres(s["theirs_direction"][n])
        dx, dy = ox - x, oy - y
        if hypot(dx, dy) > 14:
            continue
        rx, ry = ux - vx, uy - vy
        speed2 = rx * rx + ry * ry
        nearest = -(dx * rx + dy * ry) / max(.0001, speed2)
        # A tackle can reach a ball slightly before the two bodies meet.
        for j in range(11):
            if hypot(dx + j * rx, dy + j * ry) <= 2.4:
                if nearest >= 0 or j == 0:
                    v = (j, hypot(dx, dy), n)
                    if best is None or v < best:
                        best = v
                break
    if best is not None:
        return dict(ticks=best[0], gap=best[1], rival=best[2])


def briefing(game, i):
    from passing_targets import held_key
    from player_context import KEY_TO_ACTION, messages_at
    from tactical_context import lane_gap, xy
    rows = game["decisions"]
    s = rows[i]["state"]
    if s["active"] != 0 or s["possession"] != [0, 0] or s["mode"] != "normal":
        return None
    start = i
    while start > 0 and i - start < 5:
        prior = rows[start-1]["state"]
        if prior["active"] != 0 or prior["possession"] != [0, 0] or prior["mode"] != "normal":
            break
        start -= 1
    if i - start >= 5:
        return None
    threat = closing_threat(rows[start]["state"])
    if not threat:
        return None
    fs = game["features"].copy()
    cfg = fs.pop("keeper_closing_time")
    current = messages_at(dict(game, features=fs), i)[1]["content"]
    if "preference is " not in current:
        return None
    usual = current.split("preference is ",1)[1][0]
    initial = rows[start]["state"]
    x, y = xy(initial["ball"])
    ox, oy = xy(initial["theirs"][threat["rival"]])
    sign = -1 if oy >= y else 1
    if abs(oy-y)<.012:
        sign = -1 if y>=0 else 1
    side = "upper" if sign < 0 else "lower"
    toward = "8" if sign < 0 else "2"
    if cfg["mode"] == "step_aside":
        first = toward
    else:
        first = "p"
    if i > start and rows[start].get("reply") != first:
        return None
    if i > start and any(r.get("reply") not in (toward, "5") for r in rows[start+1:i]):
        return None
    if i > start and i-start > (4 if first == "p" else 2):
        return None
    # With the pass already queued, aim through its wind-up. The native engine
    # may select a different receiver, so the wording only describes the lane.
    if i == start and first == "p":
        rivals = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
        xys = [xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on]
        if not any(3 <= sign*(py-y)*54.4 and 0 < (px-x)*54.4 <= 24
                   and hypot(px-x,py-y)*54.4<=25 and lane_gap((x,y),(px,py),rivals)*54.4>=1.25 for px,py in xys):
            return None
        key, detail = "p", f"start a short pass with a teammate open on the {side} side"
    else:
        key = "5" if held_key(s)==toward else toward
        detail = (f"aim the queued pass toward the {side} touchline" if first=="p" else
                  f"move toward the {side} touchline, away from the challenger")
        if i==start and key != first:
            return None
    if key == usual:
        return None
    estimate = "within half a second" if threat["ticks"]<=5 else "within one second"
    prompt = (f"@ is our goalkeeper. An attacker is closing the kicking lane {estimate}. "
              f"{usual}={KEY_TO_ACTION[usual].replace('_',' ')} | {key}={detail}")
    return prompt, (usual,key), dict(button=key,first=i==start,**threat)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["keeper_closing_time"]["system"]),
                dict(role="user",content=cue[0])]
