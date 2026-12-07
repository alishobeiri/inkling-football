"""Offer runner tracking, pressure on a first touch, and supported pressure upfield."""
from math import dist

from first_touch_duel import receiving
from guard_receiver import METRES, ranked_targets
from tactical_context import direction, xy

GUIDE = ("You control @. Our goal is left. Run goal-side with an uncovered runner when a teammate can "
         "handle the passer. Challenge a reachable first touch when you can win it. High up the field, "
         "you can ask a teammate to close the ball while you screen the pass out. Drop if they beat the "
         "press or cover disappears. Choose one listed native button each time.")


def high_trap(s):
    side, carrier = s["possession"]
    active = s["active"]
    ball = xy(s["ball"])
    if side != 1 or not active or s["mode"] != "normal" or ball[0] < .36 or s["ball"][2] > 1.4:
        return None
    me = xy(s["ours"][active])
    helpers = {k:xy(p) for k,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
               if k not in (0,active) and on}
    if not helpers or dist(me,ball)*METRES > 18:
        return None
    helper = min(helpers,key=lambda k:dist(helpers[k],ball))
    if dist(helpers[helper],ball)*METRES > 10 or sum(
            p[0] < ball[0]-.12 and abs(p[1]) < .38 for k,p in helpers.items() if k!=helper) < 2:
        return None
    outlets = []
    for shirt,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not on or shirt in (0,carrier):
            continue
        x,y = xy(p)
        dx,dy = x-ball[0],y-ball[1]
        if dx > -.04 or not 5 <= dist((x,y),ball)*METRES <= 25:
            continue
        along = ((me[0]-ball[0])*dx+(me[1]-ball[1])*dy)/(dx*dx+dy*dy)
        along = min(.82,max(.32,along))
        lane = ball[0]+along*dx,ball[1]+along*dy
        gap = dist(me,lane)*METRES
        if gap <= 8:
            outlets.append((gap,shirt,lane))
    if outlets:
        gap,shirt,lane = min(outlets)
        step = "x" if gap < .8 else direction(lane,me)
        return dict(helper=helper, outlet=shirt, screen=step)


def trap_trigger(rows,i):
    s = rows[i]["state"]
    if i and rows[i-1]["state"]["possession"] == s["possession"]:
        return None
    for j in range(i-1,max(-1,i-32),-1):
        prev = rows[j]["state"]
        if prev["mode"] != "normal" or prev["score"] != s["score"]:
            break
        side,shirt = prev["possession"]
        if side == -1:
            continue
        if side == 1 and shirt != s["possession"][1] and (s["ball"][0]-prev["ball"][0])*METRES >= 3:
            return "back pass"
        break
    if abs(xy(s["ball"])[1])*METRES >= 20:
        return "wide reception"
    return None


def briefing(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows = game["decisions"]
    s = rows[i]["state"]
    cfg = game["features"]["defensive_intent"]
    mode = cfg["mode"]
    backpass_only = mode in ("backpass","backpass_screen")
    sticky = s["sticky"]
    # A press can survive a loose ball, a change of control, or a stoppage in GRF.
    for held,start,stop,limit in (("team_pressure","b","B",10),("pressure","c","C",4)):
        if held not in sticky:
            continue
        began = next((j for j in range(i-1,max(-1,i-limit-2),-1) if rows[j].get("reply")==start),None)
        unchanged = (began is not None and i-began < limit and s["mode"]=="normal"
                     and s["possession"]==rows[began]["state"]["possession"]
                     and s["active"]==rows[began]["state"]["active"] and s["score"]==rows[began]["state"]["score"])
        if unchanged and start=="b" and (trap:=high_trap(s)):
            key = trap["screen"]
            return (f"Teammate pressing high. {key}=screen the outlet to their #{trap['outlet']} | B=call off the press",
                    (key,"B"),dict(phase="screen",button=key))
        if unchanged and start=="c":
            return "Pressing the carrier. 5=continue | C=release pressure",("5","C"),dict(phase="duel",button="5")
        return f"Press ended. {stop}=release pressure",(stop,),dict(phase="release",button=stop)
    if s["mode"]!="normal" or s["possession"][0]!=1 or not s["active"]:
        return None
    phase = None
    alternatives = {}
    ball = xy(s["ball"])
    if (ball[0] >= .36 and mode in ("high","backpass","backpass_screen") and (trigger:=trap_trigger(rows,i))
            and (not backpass_only or trigger=="back pass") and (trap:=high_trap(s))):
        phase,key = "high","b"
        intro = f"Their {trigger} high upfield. A teammate can close. @ can screen their #{trap['outlet']}."
        label = "call teammate to press high"
        alternatives[trap["screen"]] = f"screen their #{trap['outlet']} without calling help"
        if dist(xy(s["ours"][s["active"]]),ball)*METRES <= 4:
            alternatives["c"] = "press the carrier yourself"
        if mode=="backpass_screen":
            phase,key = "screen_only",trap["screen"]
            label = alternatives.pop(key)
    elif backpass_only:
        return None
    elif (duel:=receiving(rows,i)) and duel["source"]=="their pass":
        phase,key = "touch","c"
        intro = f"Their #{duel['shirt']} just received a pass within {round(duel['gap'])} m of @."
        label = "press the first touch"
    elif ball[0] < .20 and (i == 0 or rows[i-1]["state"]["possession"]!=s["possession"]
                            or rows[i-1]["state"]["active"]!=s["active"] or s["steps_left"]%6==0):
        target = next((t for t in ranked_targets(s,range(1,11)) if t["gap"]<=7 and t["other_cover"]>=5
                       and xy(s["theirs_direction"][t["runner"]])[0]*METRES < -.18),None)
        if target:
            phase,key = "track",target["mark"]
            intro = f"A teammate is closer to the passer. Their #{target['runner']} is running toward our goal."
            label = f"track #{target['runner']} goal-side"
            if dist(xy(s["ours"][s["active"]]),ball)*METRES <= 4:
                alternatives["c"] = "press the carrier yourself"
    if phase is None:
        return None
    fs = game["features"].copy()
    del fs["defensive_intent"]
    ordinary = messages_at(dict(game,features=fs),i)[-1]["content"]
    controls = keys_for(*options(game["features"]))
    choices = {k:controls[k].replace("_"," ") for k in displayed_keys(ordinary,controls)}
    choices.update(alternatives)
    choices[key] = label
    order = list(choices)
    if (s["steps_left"]+s["active"])%2:
        order.reverse()
    text = intro+" "+" | ".join(f"{k}={choices[k]}" for k in order)
    return text,tuple(order),dict(phase=phase,button=key)


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["defensive_intent"]["system"]),
                dict(role="user",content=cue[0])]
