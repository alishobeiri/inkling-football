"""Offer the pursuit adjustment when the defender is outside the carrier or has inside cover."""
from math import dist

from dribble_pursuit import METRES, briefing as pursuit_briefing
from tactical_context import xy


def briefing(game, i):
    s = game["decisions"][i]["state"]
    side, owner = s["possession"]
    n = s["active"]
    if side != 1 or not n or not owner or s["mode"] != "normal":
        return None
    runner = xy(s["theirs"][owner])
    me = xy(s["ours"][n])
    cfg = game["features"]["pursuit_cover"]
    if cfg["mode"] == "outside":
        if abs(me[1]) <= abs(runner[1]):
            return None
    elif cfg["mode"] == "covered":
        if not any(p[0] < runner[0] and dist(xy(p),runner)*METRES < 9
                   for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (0,n) and on):
            return None
    else:
        raise ValueError(f"Unknown pursuit position {cfg['mode']}")
    features = game["features"].copy()
    del features["pursuit_cover"]
    features["dribble_pursuit"] = dict(mode="block",system=cfg["system"])
    return pursuit_briefing(dict(game,features=features),i)


def messages(game, i):
    cue = briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["pursuit_cover"]["system"]),
                dict(role="user",content=cue[0])]
