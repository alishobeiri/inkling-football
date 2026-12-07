"""Identify a sprinting defender reaching a dribbler before the next change of possession."""
from math import dist,hypot

from tactical_context import xy


def challenge(rows,i):
    if not i:
        return None
    s=rows[i]["state"]
    n=s["active"]
    side,carrier=s["possession"]
    if (side!=1 or not n or not carrier or s["mode"]!="normal" or s["ball"][0]>.20
            or s["ball"][2]>1.15 or "sprint" not in s["sticky"]):
        return None
    prev=rows[i-1]["state"]
    if prev["active"]!=n or prev["mode"]!="normal" or prev["score"]!=s["score"]:
        return None
    p=xy(s["ours"][n])
    b=xy(s["ball"])
    gap=dist(p,b)*54.4
    old_gap=dist(xy(prev["ours"][n]),xy(prev["ball"]))*54.4
    if gap>3 or old_gap<gap+.12 or hypot(*xy(s["ours_direction"][n]))*54.4<.32:
        return None
    return dict(active=n,carrier=carrier,gap=round(gap,2),closing=round(old_gap-gap,2))
