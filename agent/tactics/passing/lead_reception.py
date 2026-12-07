"""Read the race for a low ball before our outfielder wins it while protecting a clean lead."""
from math import dist, hypot

from passing_targets import held_key
from short_pass_projection import UNIT
from shot_preparation import metres
from tactical_context import direction


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def unit(x, y):
    length = max(.01, hypot(x, y))
    return x/length, y/length


def ahead(pos, vel, ticks):
    return pos[0]+ticks*vel[0], pos[1]+ticks*vel[1]


def read(state, include_scoreless=False):
    side, owner = state["possession"]
    n = state["active"]
    if (n <= 0 or (not state["score"][0] and not include_scoreless) or state["score"][1] or state["mode"] != "normal" or
            side == 0 or not -.97 < state["ball"][0] < -.03 or state["ball"][2] > 1.25):
        return
    me, ball = metres(state["ours"][n]), metres(state["ball"])
    v, bv = metres(state["ours_direction"][n]), metres(state["ball_direction"])
    gap = dist(me, ball)
    if gap > 5.5:
        return
    times = (1, 2, 3, 4)
    arrival = min(times, key=lambda t: dist(ahead(me,v,t), ahead(ball,bv,t)))
    meet = ahead(ball,bv,arrival)
    miss = dist(ahead(me,v,arrival),meet)
    if miss > 2.0 or gap > 2.2 and gap-miss < .45:
        return
    rivals = [(j, metres(p), metres(state["theirs_direction"][j])) for j,(p,on) in
              enumerate(zip(state["theirs"],state["theirs_active"])) if on]
    if not rivals:
        return
    rival, enemy, ev = min(rivals,key=lambda o:dist(ahead(o[1],o[2],arrival),meet))
    en = ahead(enemy,ev,arrival)
    pressure = dist(en,meet)
    if pressure > 3.5:
        return
    # en-to-ball points away from the challenger. If both occupy the contact spot,
    # current body separation still defines the two shoulders.
    away = unit(meet[0]-en[0],meet[1]-en[1])
    if pressure < .25:
        away = unit(me[0]-enemy[0],me[1]-enemy[1])
    to_ball = unit(meet[0]-me[0],meet[1]-me[1])
    velocity = unit(*v)
    head = held_key(state)
    depth, width = 54.4+ball[0], abs(ball[1])
    return dict(shirt=n, side=side, rival=rival, me=me, ball=ball, meet=meet, enemy=en, v=v,
                speed=hypot(*v), bv=bv, bspeed=hypot(*bv), gap=gap, miss=miss, pressure=pressure,
                depth=depth, width=width, time=arrival, away=away, to_ball=to_ball, velocity=velocity,
                head=head, sprint="sprint" in state["sticky"], carrier=owner)


def vectors(f):
    """Action-conditioned separation, reach and field geometry in physical metres."""
    base=[1., float(f["side"]==1), min(f["gap"],5)/4, f["pressure"]/3.5, f["miss"]/2,
          f["time"]/4, min(f["speed"],1), min(f["bspeed"],2)/2, max(0,1-f["depth"]/30),
          f["width"]/35, float(f["sprint"])]
    result={}
    for key,u in UNIT.items():
        t=f["time"]
        # A player keeps some of their existing stride while leaning into a turn.
        stride=max(.38,min(.85,f["speed"]+.18))
        motion=(.5*f["v"][0]+.5*stride*u[0],.5*f["v"][1]+.5*stride*u[1])
        body=ahead(f["me"],motion,t)
        touch=ahead(f["meet"],u,1.5)
        reach=dist(body,f["meet"])
        room=dist(touch,f["enemy"])
        goal=unit(-54.4-f["meet"][0],-f["meet"][1])
        boundary=min(54.4-abs(touch[0]),35.1-abs(touch[1]))
        qualities=[dot(u,f["to_ball"]),dot(u,f["away"]),dot(u,f["velocity"]),dot(u,goal),
                   min(4,reach)/3,min(5,room)/4,min(3,boundary)/3,
                   float(key==f["head"])]
        result[key]=[v*b for v in qualities for b in base]
    return result


def headings(f):
    meet=direction(f["meet"],f["me"])
    # Try to keep a reachable ball on the far side of the body from the rival.
    def advantage(key):
        u=UNIT[key]
        reaching=dot(u,f["to_ball"]); separation=dot(u,f["away"])
        return reaching*(.3+min(2,f["gap"])*.45)+separation+.18*dot(u,f["velocity"])
    carry=max(UNIT,key=advantage)
    return dict(meet=meet if meet in UNIT else carry,shield=carry)


def recommend(f, usual, config):
    if usual not in UNIT or config.get("phase") not in ("both", str(f["side"])):
        return usual
    if config["method"] != "fitted":
        return headings(f)[config["method"]]
    weights = config["weights"]
    values = {key:sum(a*b for a,b in zip(x,weights,strict=True)) for key,x in vectors(f).items()}
    best = max(values,key=values.get)
    return best if values[best]-values[usual] >= config["threshold"] else usual


from sampling_protocol import MENU_SUFFIX

SYSTEM = ("You control the outfielder marked @. Our goal is left. Protect our lead by winning the "
          "next touch and keeping it. When the ball is still contested, read the ball and the opponent's "
          "approach. Decide which movement keeps the ball within reach and the challenger away from "
          "your next touch. Choose one displayed button."+MENU_SUFFIX)
NAMES = dict(zip("63214789",("right","down-right","down","down-left","left","up-left","up","up-right")))


def choice(rows,i,key,cfg):
    if key not in UNIT:
        return
    s=rows[i]["state"]
    f=read(s, include_scoreless=cfg.get("include_scoreless", False))
    if not f:
        return
    if not s["score"][0] and cfg.get("scoreless_carrier_only") and f["side"] != 1:
        return
    recent = rows[max(0,i-17):i]
    same_player_only = cfg.get("refresh_on_switch", False)
    if any(r.get("lead_contact") and (not same_player_only or r["state"]["active"] == f["shirt"])
           for r in recent):
        return
    if cfg["method"]=="menu":
        alternatives=list(dict.fromkeys((key,*headings(f).values())))
    else:
        alternatives=list(dict.fromkeys((key,recommend(f,key,cfg))))
    if len(alternatives)==1:
        return
    def label(k):
        u=UNIT[k];stride=max(.38,min(.85,f["speed"]+.18))
        motion=(.5*f["v"][0]+.5*stride*u[0],.5*f["v"][1]+.5*stride*u[1])
        miss=dist(ahead(f["me"],motion,f["time"]),f["meet"])
        space=dist(ahead(f["meet"],u,1.5),f["enemy"])
        return f"{k}={NAMES[k]}, body to ball {miss:.1f} m at contact, rival clearance 1.5 m along this path {space:.1f} m"
    desc="Loose ball" if f["side"]==-1 else f"Their #{f['carrier']} has the ball"
    menu=[label(k) for k in alternatives]
    if (s["steps_left"]+f["shirt"])%2:
        menu.reverse()
    score = f"Leading {s['score'][0]}-0" if s["score"][0] else "Tied 0-0"
    text=(f"{desc}. {score}. @ #{f['shirt']} is {f['gap']:.1f} m from the ball, "
          f"{f['depth']:.0f} m from our goal line. At the projected meeting point in {f['time']/10:.1f} s, "
          f"opponent #{f['rival']} is {f['pressure']:.1f} m away. "+
          " | ".join(menu))
    return text,dict(original=key,options=alternatives,rival=f["rival"],phase=f["side"])
