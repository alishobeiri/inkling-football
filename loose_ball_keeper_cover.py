"""Read which outfielder can challenge the next touch while the goalkeeper covers goal."""
from math import dist

from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction


def forecast(rows, i):
    s=rows[i]["state"]
    side,carrier=s["possession"]
    ball=metres(s["ball"])
    if side==0 or s["mode"]!="normal" or ball[0]>-26 or s["ball"][2]>1.4:
        return
    vx,vy=metres(s["ball_direction"] if side<0 else s["theirs_direction"][carrier])
    last_passer=None
    if side<0:
        for r in reversed(rows[max(0,i-20):i]):
            prev=r["state"]
            if prev["score"]!=s["score"] or prev["mode"]!="normal":
                break
            if prev["possession"][0]>=0:
                if prev["possession"][0]==0:
                    last_passer=prev["possession"][1]
                break
    for t in (2,4,6,8):
        touch=(ball[0]+t*vx,ball[1]+t*vy)
        if abs(touch[0])>=54.4 or abs(touch[1])>=35:
            continue
        gaps=[(dist(projected(s,"ours",j,t),touch),j) for j,on in enumerate(s["ours_active"])
              if j and on and j!=last_passer]
        if not gaps:
            continue
        gap,n=min(gaps)
        keeper=dist(projected(s,"ours",0,t),touch)
        rival=min(dist(projected(s,"theirs",j,t),touch) for j,on in enumerate(s["theirs_active"]) if on)
        if gap<=2.5 and gap+2<=keeper and (side==1 or gap<=rival+.6):
            return dict(shirt=n,ticks=t,defender_m=round(gap,2),keeper_m=round(keeper,2),
                        rival_m=round(rival,2),loose=side<0,point=touch)


SYSTEM = ("You control one outfield player, @, defending the left goal. Let the outfielder who "
          "can reach a loose ball play it, with the goalkeeper covering behind. If you are that "
          "outfielder, judge the approaching ball and your momentum. Get there in time to take a "
          "touch or clear it under pressure. " + DELIBERATION + MENU_SUFFIX)
LABELS = keys_for(False, True)


def choice(rows, i, key):
    state = rows[i]["state"]
    shirt = state["active"]
    if (not shirt or state["possession"][0] != -1 or state["mode"] != "normal"
            or metres(state["ours_direction"][0])[0] < .12):
        return
    if any(r.get("target_comparison", {}).get("cover_loose_ball")
           for r in rows[max(0, i-10):i]):
        return
    race = forecast(rows, i)
    if not race or race["shirt"] != shirt:
        return
    here = projected(state, "ours", shirt, 1)
    target = race["point"]
    heading = direction(target, here)
    # Do not cancel a clearance simply to move a few centimetres to a ball at our feet.
    if dist(target, here) < 1.3 or heading == "5" or heading == key:
        return
    if held_key(state) == heading:
        return
    options = [f"{heading}={LABELS[heading].replace('_',' ')} to meet the ball",
               f"{key}={LABELS[key].replace('_',' ')}"]
    if state["steps_left"] % 2:
        options.reverse()
    report = (f"The keeper is starting forward. You are our closest covering outfielder, @ #{shirt}. "
              f"In {race['ticks']/10:.1f} s the loose ball projects {race['defender_m']:.1f} m "
              f"from you on your current run, {race['rival_m']:.1f} m from the nearest opponent, "
              f"and {race['keeper_m']:.1f} m from the keeper. ")
    return report + " | ".join(options), dict(cover_loose_ball="start", shirt=shirt,
                                               original=key, move=heading)


