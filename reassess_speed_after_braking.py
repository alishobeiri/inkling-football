"""Give the outfielder one opportunity to resume sprint after easing off in a defensive duel."""
from math import dist

from brake_before_the_shot import reconsider as brake
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected, UNIT
from shot_preparation import metres


DELAY=6
SYSTEM=("Six ticks ago @ eased off sprint near an attacker. Read the new positions. If the opponent has "
        "escaped, accelerate in pursuit. If the opponent is still within reach or the next touch is crowded, "
        "use controlled speed. Sprint leaves the existing movement direction held. Choose one listed button."+BALANCED_SUFFIX)


def reconsider(game,t,key,choose):
    row=game["decisions"][t]
    s=row["state"]
    if game.get("speed_recheck")==t:
        n=s["active"]
        hold=held_key(s)
        if not n or s["mode"]!="normal" or s["score"][1] or "sprint" in s["sticky"] or key not in UNIT or not hold:
            return key
        team,owner=s["possession"]
        ball=metres(s["ball"])
        target=metres(s["ours"][n])
        if team==1:
            where=projected(s,"theirs",owner,4)
            possession=f'Their #{owner} has it'
        elif team==0:
            where=projected(s,"ours",owner,4)
            possession=f'Our #{owner} has it'
        else:
            dx,dy=metres(s["ball_direction"])
            where=ball[0]+4*dx,ball[1]+4*dy
            possession="The ball is loose"
        after=dist(projected(s,"ours",n,4),where)
        near=min(dist(target,metres(p)) for j,p in enumerate(s["theirs"]) if s["theirs_active"][j])
        text=(f'@ #{n} slowed 0.6 s ago. {possession}. @ is {dist(target,ball):.1f} m from the ball, '
              f'{after:.1f} m in 0.4 s if current motion continues. The nearest opponent is {near:.1f} m from @. '
              f'{key}=move {KEY_TO_ACTION[key].replace("_"," ")} at controlled speed | r=resume sprint '
              f'{KEY_TO_ACTION[hold].replace("_"," ")} now')
        picked=choose(pair(SYSTEM,text))
        if picked not in (key,"r"):
            raise ValueError("Unlisted recovery speed")
        return picked
    pick=brake(game,t,key,choose)
    if pick=="R" and pick!=key:
        game["speed_recheck"]=t+DELAY
    return pick
