"""Show an approaching tackle while our ball carrier still has room to change pace or direction."""
from math import dist, hypot

from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import KEYS, xy
from turnover_steps import VECTORS
from concession_risk import messages as ranked

GUIDE = ("@ has carried the ball into pressure in our half. Sprint stays held until released. "
         "A shorter next touch or a cut away from the defender can keep possession. Keep going "
         "when you can beat the challenge. Choose one displayed button.")


def briefing(game, i):
    rows=game["decisions"]
    s=rows[i]["state"]
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"]!=[0,n] or not -.90<s["ball"][0]<.0
            or "sprint" not in s["sticky"] or "dribble" in s["sticky"] or i<3):
        return None
    me=xy(s["ours"][n])
    vel=xy(s["ours_direction"][n])
    heading=held_key(s)
    if heading is None or hypot(*vel)*54.4 < .25:
        return None
    # Focus on an established carry. A different kick may already be queued during a first touch.
    for r in rows[i-3:i]:
        old=r["state"]
        if (old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"]!=s["possession"]
                or r.get("reply") in ("s","p","l","h")):
            return None
    opponents=[(xy(p),xy(v)) for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    def gap_after(t,ours):
        return min(dist(ours,(x+t*u,y+t*v)) for (x,y),(u,v) in opponents)*54.4
    now=gap_after(0,me)
    if not 2.5 <= now <= 7:
        return None
    near=min(gap_after(t,(me[0]+t*vel[0],me[1]+t*vel[1])) for t in range(1,6))
    if near>2.5 or near>now-1:
        return None
    base=ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if base not in (heading,"5","r"):
        return None
    if game["features"]["threatened_carry"]["mode"]=="brake":
        alternative="R"
        description="release sprint before the challenge"
    else:
        idx=KEYS.index(heading)
        speed=hypot(*vel)
        options=[]
        for side in (-1,1):
            key=KEYS[(idx+side)%8]
            vx,vy=VECTORS[key]
            # Forecast a gradual turn, taking account of the current running momentum.
            future=(me[0]+2*vel[0]+4*speed*vx,me[1]+2*vel[1]+4*speed*vy)
            if abs(future[1]) < .60 and future[0]>-.97:
                options.append((gap_after(6,future),key))
        if not options:
            return None
        room,alternative=max(options)
        if room < max(2.7,gap_after(6,(me[0]+6*vel[0],me[1]+6*vel[1]))+.8):
            return None
        description=f"cut {KEY_TO_ACTION[alternative].replace('_',' ')} around the challenge"
    return ("Our half. @ has the ball at sprint speed. A defender is closing across the next touch. "
            f"5=keep running on this heading | {alternative}={description}",("5",alternative))


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["threatened_carry"]["system"]),
                dict(role="user",content=cue[0])]
