"""Choose a single outfield response as a hard opponent carries toward our goal."""
from math import dist

from defensive_switch import SWITCH_RULES
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction

SYSTEM = ("Control @ for one football tick. Defend the left goal. Anticipate the carrier's next touch, "
          "protect the route to goal, and leave the keeper as cover. " + SWITCH_RULES +
          " Choose one displayed button." + MENU_SUFFIX)
LABELS = keys_for(False,True)


def choice(rows, i, original):
    s=rows[i]["state"]
    side,carrier=s["possession"]
    n=s["active"]
    if (side!=1 or carrier<=0 or n<=0 or s["mode"]!="normal" or s["steps_left"]%12 or
            s["ball"][2]>1.6 or original not in LABELS):
        return
    ball=metres(s["theirs"][carrier])
    if not -49<ball[0]<-12 or abs(ball[1])>26:
        return
    me=metres(s["ours"][n])
    gap=dist(me,ball)
    if gap>14:
        return
    vx,vy=metres(s["theirs_direction"][carrier])
    touch=(ball[0]+3*vx,ball[1]+3*vy)
    others=[(dist(metres(p),touch),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,n)]
    if not others:
        return
    help_gap,helper=min(others)
    goal=(-54.4,0)
    gd=max(1,dist(touch,goal))
    block=(touch[0]+4*(goal[0]-touch[0])/gd,touch[1]+4*(goal[1]-touch[1])/gd)
    actions={original}
    actions.update([direction(touch,me),direction(block,me)])
    if help_gap+1<dist(me,touch):
        actions.add("w")
    if gap<3.2:
        actions.add("t")
    if gap>3 and "sprint" not in s["sticky"] and held_key(s):
        actions.add("r")
    if len(actions)<2:
        return
    dx=me[0]-ball[0];dy=me[1]-ball[1]
    keeper=metres(s["ours"][0])
    def moving(value):return round(value,1)+0.
    text=(f"Our goal left. Carrier {ball[0]+54.4:.0f} m from goal line, {ball[1]:+.0f} m laterally. "
          f"Carrier velocity ({moving(vx):+g},{moving(vy):+g}) m/tick. @ #{n} relative to him "
          f"({dx:+.0f},{dy:+.0f}) m; positive x is behind a carrier attacking left. "
          f"Our #{helper} is {help_gap:.0f} m from his projected touch; keeper {54.4+keeper[0]:.0f} m off line. "
          f"Current heading {LABELS.get(held_key(s),'none')}, sprint {'on' if 'sprint' in s['sticky'] else 'off'}. ")
    keys=sorted(actions)
    text+=" | ".join(f"{k}={LABELS[k].replace('_',' ')}" for k in keys)
    return text,dict(hard_defense_rl="start",original=original,keys=keys)
