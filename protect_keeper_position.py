"""Let the closest outfielder cover the shooting position when the keeper starts forward."""
from math import dist

from defender_before_keeper import LABELS,race
from passing_targets import held_key
from sampling_protocol import DELIBERATION,MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction

SYSTEM=("You control @. Our goalkeeper is starting forward. If an outfielder can get between the ball "
        "and goal, protect the shooting lane so the keeper can stay home. The game chooses goalkeeper "
        "movement automatically. Compare intercepting the attacker's route with the displayed alternative. "
        +DELIBERATION+MENU_SUFFIX)


def choice(rows,i,key,cfg):
    s=rows[i]["state"]
    if s["possession"][0]!=1 or not s["active"] or s["mode"]!="normal":
        return
    if metres(s["ours_direction"][0])[0]<.12 or not (f:=race(s)):
        return
    n=f["active"];other=f["shirt"];target=f["shooting_point"]
    for j in range(i-1,max(-1,i-7),-1):
        prior=rows[j]
        if prior["state"]["possession"]!=s["possession"] or prior["state"]["score"]!=s["score"]:
            break
        if prior.get("target_comparison",{}).get("defender_first"):
            return
    pos=projected(s,"ours",n,2.4)
    margin=dist(pos,target)-f["attacker_gap"]
    # The goalie weighs a teammate's distance to the shooting point against that of the attacker.
    # A defender already in the path can hold or track this lane without an additional keeper call.
    if margin>7 or (n!=other and dist(pos,target)>12):
        if other==n or key=="w":
            return
        from opponent_receiver import probabilities,weights
        from switch_forecast import encode
        odds=probabilities(*encode(s,rows[max(0,i-12):i]),weights(cfg["path"],cfg["sha256"]))
        if odds[other]<.70 or f["shooting_gap"]>f["attacker_gap"]+3:
            return
        move="w"
        label=f"switch (likely #{other}) to protect the shooting lane"
    else:
        gap=dist(pos,target)
        if gap<1.3:
            move="x" if held_key(s) else "5"
            label="hold the shooting lane"
        else:
            move=direction(target,pos)
            if move==held_key(s):
                if "sprint" in s["sticky"] or gap<=3:
                    return
                move="r"
            label=LABELS[move].replace("_"," ")+" to get between the ball and goal"
    if move==key:
        return
    opts=(f"{move}={label}",f"{key}={LABELS[key].replace('_',' ')}")
    if (s["steps_left"]+n)%2:
        opts=opts[::-1]
    text=(f"Keeper {f['depth']:.1f} m off the line and moving forward. Our #{other} is projected "
          f"{f['gap']:.1f} m from the next touch. To the estimated shooting position: "
          f"their #{f['carrier']} {f['attacker_gap']:.1f} m, @ #{n} {dist(pos,target):.1f} m. ")
    return text+" | ".join(opts),dict(defender_first="start",shirt=other,move=move,original=key)
