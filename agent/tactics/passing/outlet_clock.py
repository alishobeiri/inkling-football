"""Compare a short pass's observed wind-up with a closing opponent's travel time."""
from math import dist

from tactical_context import xy


def closing_ticks(s):
    n=s["active"]
    p=xy(s["ours"][n])
    u=xy(s["ours_direction"][n])
    opponents=[(xy(q),xy(v)) for q,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    for t in range(1,10):
        # The carrier has just slowed. Limit forward drift as the held direction comes off.
        body=p[0]+min(t,3)*u[0],p[1]+min(t,3)*u[1]
        if any(dist(body,(q[0]+t*v[0],q[1]+t*v[1]))*54.4<=1.8 for q,v in opponents):
            return t
    return None


def chasing_ticks(s,delay,pace):
    """Allow the challenger to turn toward the expected receiving point after a short reaction."""
    n=s["active"]
    p=xy(s["ours"][n])
    u=xy(s["ours_direction"][n])
    opponents=[(xy(q),xy(v)) for q,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    for t in range(1,7):
        lead=min(delay,t)
        body=p[0]+min(t,3)*u[0],p[1]+min(t,3)*u[1]
        reach=1.8+(t-lead)*pace
        if any(dist(body,(q[0]+lead*v[0],q[1]+lead*v[1]))*54.4<=reach for q,v in opponents):
            return t
    return None


def briefing(game, i):
    from circulation import anchor, briefing as circulation_briefing
    rows = game["decisions"]
    start = anchor(rows, i)
    if start is None or start == i:
        return None
    cue = circulation_briefing(game, i)
    if not cue or cue[2]["phase"] != "draw":
        return None
    cfg = game["features"]["outlet_clock"]
    if chasing_ticks(rows[i]["state"], cfg["delay"], cfg["pace"]) is None:
        return None
    options = cue[0].split(". ", 1)[1]
    return ("A short pass usually takes half a second to leave your foot. "
            "A closing defender may reach you in that time. " + options, cue[1], cue[2])


def messages(game, i):
    cue = briefing(game, i)
    if cue:
        return [dict(role="system", content=game["features"]["outlet_clock"]["system"]),
                dict(role="user", content=cue[0])]
