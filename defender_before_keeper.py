"""Identify an outfielder who can get to a dangerous ball ahead of the goalkeeper."""
from math import dist, hypot

from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from tactical_context import direction

SYSTEM=("You control one player, @. Our goal is left. Keep the goalkeeper as cover when an outfielder "
        "can get to the ball. Step into the attacker's path early with that defender. The game controls "
        "the goalkeeper's positioning and chooses the player on a switch. "+DELIBERATION+MENU_SUFFIX)
LABELS=keys_for(False,True)


def race(s):
    side,carrier=s["possession"]
    n=s["active"]
    if side!=1 or not n or not carrier or s["mode"]!="normal" or s["ball"][2]>1.5:
        return
    x,y=projected(s,"theirs",carrier,0)
    if not -49<x<-24 or abs(y)>20:
        return
    kx,ky=projected(s,"ours",0,0)
    if kx+54.4>7 or dist((kx,ky),(x,y))<6:
        return
    cx,cy=projected(s,"theirs",carrier,3.2)
    if cx>x+.3:
        return
    goal_distance=hypot(54.4+cx,cy)
    remaining=max(0,goal_distance-20*min(1.,goal_distance/40))
    target=(cx-(54.4+cx)*remaining/goal_distance,cy*(1-remaining/goal_distance))
    players={j:projected(s,"ours",j,2.4) for j,on in enumerate(s["ours_active"]) if j and on}
    # Compare the outfielders on the attacker's path, not simply their distance to goal.
    horizon=6
    ahead=projected(s,"theirs",carrier,horizon)
    threat=(ahead[0]-.8,ahead[1])
    gaps={j:dist(pos,threat) for j,pos in players.items()}
    if n not in gaps:
        return
    defender=min(gaps,key=gaps.get)
    keeper_gap=dist(projected(s,"ours",0,2.4),threat)
    if gaps[defender]>6 or gaps[defender]+2>=keeper_gap:
        return
    return dict(shirt=defender,active=n,gap=gaps[defender],own_gap=gaps[n],keeper_gap=keeper_gap,
                depth=kx+54.4,carrier=carrier,intercept=threat,shooting_point=target,
                shooting_gap=dist(players[defender],target),attacker_gap=remaining)


def choice(rows,i,key,cfg):
    s=rows[i]["state"]
    f=race(s)
    if not f:
        return
    n=s["active"]
    defender=f["shirt"]
    for j in range(i-1,max(-1,i-8),-1):
        prior=rows[j]
        if prior["state"]["possession"]!=s["possession"] or prior["state"]["score"]!=s["score"]:
            break
        if prior.get("target_comparison",{}).get("defender_first"):
            return
    if n==defender:
        pos=projected(s,"ours",n,2.4)
        move=direction(f["intercept"],pos)
        if dist(pos,f["intercept"])<1.2 or move=="5":
            return
        if move==held_key(s):
            if "sprint" in s["sticky"] or f["gap"]<3.2:
                return
            move="r"
        action=f"{LABELS[move].replace('_',' ')} with @{n} to meet the carrier's next touch"
    else:
        if key=="w" or f["own_gap"]<f["gap"]+2.5:
            return
        from opponent_receiver import probabilities,weights
        from switch_forecast import encode
        odds=probabilities(*encode(s,rows[max(0,i-12):i]),weights(cfg["path"],cfg["sha256"]))
        if odds[defender]<.70:
            return
        move="w"
        action=f"switch to challenge (likely #{defender})"
    if move==key:
        return
    options=(f"{move}={action}",f"{key}={LABELS[key].replace('_',' ')}")
    if (s["steps_left"]+n)%2:
        options=options[::-1]
    facts=(f"Their #{f['carrier']} is approaching our goal. Our #{defender} is projected {f['gap']:.1f} m "
           f"from the next touch, our goalkeeper {f['keeper_gap']:.1f} m. Keeper is {f['depth']:.1f} m "
           f"off the line. To the estimated shooting position, #{defender} has {f['shooting_gap']:.1f} m "
           f"and their attacker {f['attacker_gap']:.1f} m. ")
    return facts+" | ".join(options),dict(defender_first="start",shirt=defender,move=move,original=key)
