"""Recognize a loose ball the goalkeeper has just redirected under pressure."""
from math import dist,hypot

from keeper_closing_time import metres


def contact(rows,i):
    if not i:
        return None
    s,prev=rows[i]["state"],rows[i-1]["state"]
    if s["active"] or prev["active"] or s["possession"][0]!=-1 or prev["possession"][0]!=-1:
        return None
    if s["mode"]!="normal" or prev["mode"]!="normal" or s["score"]!=prev["score"]:
        return None
    ball,keeper=metres(s["ball"]),metres(s["ours"][0])
    if ball[0]>-35 or s["ball"][2]>2.0 or dist(ball,keeper)>1.8:
        return None
    if dist(metres(prev["ball"]),metres(prev["ours"][0]))>2.0:
        return None
    incoming,outgoing=metres(prev["ball_direction"]),metres(s["ball_direction"])
    if dist(incoming,outgoing)<.85 or hypot(*outgoing)>1.25:
        return None
    # A sharp change inside playing distance is visible before possession is
    # officially assigned. Exclude balls that an opponent could have touched.
    rivals=[(dist(ball,metres(p)),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if j and on]
    gap,n=min(rivals)
    if not 2.5<=gap<=15:
        return None
    if min(dist(ball,metres(p)) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on)<2.0:
        return None
    return dict(gap=gap,rival=n)
