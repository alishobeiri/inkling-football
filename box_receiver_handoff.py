"""Offer a handover after an opponent controls a dangerous ball near our box."""
from math import dist

from defensive_switch import SWITCH_RULES
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from switch_followup import transferred

SYSTEM = ("We defend the goal on the left. After their player controls a dangerous ball, "
          "decide which of our outfield players should confront them. " + SWITCH_RULES + MENU_SUFFIX)
PRESS_SYSTEM = ("We defend the goal on the left. Read who actually has control and whether that "
                "defender can challenge this touch. Release pressure when the chance passes. "
                + SWITCH_RULES + " " + PRESSURE_RULES + MENU_SUFFIX)
FORECAST_SYSTEM = ("You control @. We defend the left goal. If the likely new defender can reach "
                   "the attacker first, switch and let the original player keep their place. "
                   + SWITCH_RULES + " " + DELIBERATION + MENU_SUFFIX)
CHALLENGE_SYSTEM = ("You control @. Press when the new defender can challenge the ball carrier "
                    "before a shot. Release when the carrier escapes or possession changes. "
                    + SWITCH_RULES + " " + PRESSURE_RULES + " " + DELIBERATION + MENU_SUFFIX)


def opportunity(rows, i):
    if i == 0:
        return
    s = rows[i]["state"]
    side, carrier = s["possession"]
    n = s["active"]
    if not n or side != 1 or not carrier or s["mode"] != "normal" or s["ball"][2] > 1.4:
        return
    bx,by = metres(s["ball"])
    if not -52 < bx < -27 or abs(by) > 22:
        return
    for j in range(i-1,max(-1,i-7),-1):
        row=rows[j];before=row["state"]
        if row.get("reply")=="w" or row.get("target_comparison",{}).get("box_handoff")=="offer":
            return
        if before["possession"] != [1,carrier] or before["mode"]!="normal" or before["score"]!=s["score"]:
            break
    else:
        return
    next_pos = projected(s,"theirs",carrier,3)
    gaps = {j:dist(projected(s,"ours",j,3),next_pos) for j,on in enumerate(s["ours_active"]) if j and on}
    if n not in gaps:
        return
    helper = min(gaps,key=gaps.get)
    if gaps[n] < 5 or gaps[helper] > 6 or gaps[n]-gaps[helper] < 2.5:
        return
    return carrier, helper, gaps[n], gaps[helper]


def button(key):
    return keys_for(True,True)[key].replace("_", " ")


def choice(rows,i,key,mode,forecast=None):
    s = rows[i]["state"]
    n = s["active"]
    if mode in ("pressure","forecast_pressure"):
        if "pressure" in s["sticky"]:
            if key=="C":
                return
            text=(f"@ #{n} has pressure held. " +
                  ("The opponent still controls the ball. " if s["mode"]=="normal" and s["possession"][0]==1 else "The phase has changed. ") +
                  f"C=release pressure | {key}={button(key)} with pressure still held")
            return text,dict(box_handoff="release",original=key,**({"forecast":True} if forecast else {}))
        if (transferred(rows,i) and rows[i-1].get("target_comparison",{}).get("box_handoff")=="offer"
                and s["possession"]==rows[i-1]["state"]["possession"]):
            gap=dist(metres(s["ours"][n]),metres(s["ball"]))
            if gap<=6.5 and key!="c":
                expected=rows[i-1]["target_comparison"]["helper"]
                text=(f"The switch selected @ #{n}. Their #{s['possession'][1]} controls the ball {gap:.1f} m away. "
                      f"c=press the ball carrier now | {key}={button(key)}")
                return text,dict(box_handoff="first",original=key,expected=expected,**({"forecast":True} if forecast else {}))
    event=opportunity(rows,i)
    if not event:
        return
    who,helper,mine,theirs=event
    stay=key if key!="w" else "5"
    if forecast:
        from opponent_receiver import probabilities, weights
        from switch_forecast import encode
        chances=probabilities(*encode(s,rows[max(0,i-12):i]),weights(forecast["path"],forecast["sha256"]))
        if chances[helper]<.65:
            return
        text=(f"Their #{who} controls the ball near our penalty spot or box. "
              f"@ #{n} is projected {mine:.1f} m away. Switching likely selects #{helper}, "
              f"projected {theirs:.1f} m away. {stay}={button(stay)} with #{n} | w=switch now")
        return text,dict(box_handoff="offer",original=key,helper=helper,carrier=who,forecast=True)
    text=(f"Their #{who} has just controlled the ball near our goal. In 0.3 s @ #{n} projects "
          f"{mine:.1f} m from the carrier and our #{helper} projects {theirs:.1f} m away. "
          f"w=request a switch to confront the carrier | {stay}={button(stay)} with #{n}")
    return text,dict(box_handoff="offer",original=key,helper=helper,carrier=who)
