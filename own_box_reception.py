"""Recognize an outfield player meeting our team's loose ball in our penalty area."""
from math import dist

from short_pass_projection import projected
from shot_preparation import metres


def encounter(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"] != "normal" or s["ball"][2] > 1.25 or s["possession"] not in ([-1,-1],[0,n]):
        return
    me = metres(s["ours"][n])
    if me[0] > -37.9 or abs(me[1]) > 20.2:
        return
    ball = metres(s["ball"])
    reach = dist(me,ball)
    if reach > 3:
        return
    velocity = metres(s["ball_direction"])
    if reach > 1.5 and dist(projected(s,"ours",n,2),(ball[0]+2*velocity[0],ball[1]+2*velocity[1])) >= reach:
        return
    rivals = [(dist(me,metres(p)),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on]
    if len(rivals)<2:
        return
    gap,marker = min(rivals)
    if gap > 2.5:
        return
    owned = int(s["possession"][0] == 0)
    loose = int(s["possession"][0] == -1)
    for row in reversed(rows[max(0,i-28):i]):
        prev = row["state"]
        if prev["mode"] != "normal" or prev["score"] != s["score"]:
            return
        side,shirt = prev["possession"]
        if side == 1:
            return
        if side == 0 and loose >= 2:
            return dict(shirt=n, marker=marker, marker_gap=gap, ball_gap=reach, previous_ours=shirt)
        if row.get("target_comparison",{}).get("arrival"):
            return
        if side == -1:
            loose += 1
            continue
        if shirt != n or row.get("reply") in ("p","h","l","s"):
            return
        owned += 1
        if owned > 4:
            return
