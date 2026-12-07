"""Show the current sprint toggle, stamina and space along the active player's heading."""
from math import cos, hypot, pi, sin

from passing_targets import held_key
from tactical_context import KEYS, direction, lane_gap, xy

SPRINT_GUIDE = ("Sprint r is a toggle. On the ball, judge space to the nearest defender and the running lane. "
                "Start r once on a clear aligned run. Steer while sprint stays on. R restores close control. "
                "Take an open pass or shot immediately if ready.")


def messages(game, index):
    from player_context import messages_at
    features = game["features"].copy()
    config = features.pop("sprint_guidance")
    base = messages_at(dict(game, features=features), index)
    if "lob the cross now" in base[-1]["content"] or "shoot now from the delivery" in base[-1]["content"]:
        return base
    row = game["decisions"][index]
    s = row["state"]
    active = s["active"]
    if s["mode"] != "normal" or active == 0:
        return base
    side, owner = s["possession"]
    me = xy(s["ours"][active])
    ball = xy(s["ball"])
    opponents = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if not opponents:
        return base
    held = held_key(s)
    sprint = "sprint" in s["sticky"]
    tired = s["active_tired"]
    fatigue = "fresh" if tired < .38 else "moderately tired" if tired < .72 else "tired"
    near = min(hypot(x-me[0],y-me[1]) for x,y in opponents)
    original = base[-1]["content"]
    text = None
    if side == 0 and owner == active:
        if sprint:
            finishing = "shoot at goal" in original or "pass now" in original or "play the forward pass" in original
            if finishing:
                text = f"Sprint ON, @ {fatigue}. A kick can be played now. {original} | R=slow down if taking another touch"
            elif near < .095 or tired >= .72 or (me[0] > .62 and abs(me[1]) < .25):
                text = f"Sprint ON, @ {fatigue}. Preparing a close touch. R=release sprint for close control | 5=keep sprinting"
        elif held in ("6","9","3") and -.46 < me[0] < .65 and tired < .72 and near > config.get("space",.12):
            angle = KEYS.index(held)*pi/4
            tip = (me[0]+.20*cos(angle),me[1]+.20*sin(angle))
            clear = abs(tip[1]) < .57 and lane_gap(me,tip,opponents) > config.get("width",.08)
            quick_pass = "pass now" in original or "already faces a clear passing lane" in original
            if clear and not quick_pass:
                text = (f"@ has the ball, is {fatigue} and already runs upfield along a clear lane. "
                        f"Sprint OFF. r=accelerate into open space | {held}=keep jogging along this lane")
    elif side == -1 and not sprint and tired < .72 and config.get("through_ball"):
        vx,vy = xy(s["ball_direction"])
        target = (min(.98,ball[0]+6*vx),ball[1]+6*vy)
        key = direction(target,me)
        if vx > .009 and target[0]>me[0] and held==key and .085<hypot(target[0]-me[0],target[1]-me[1])<.36:
            text = (f"A through ball is running ahead of @, who is {fatigue} and already aligned. "
                    f"Sprint OFF. r=sprint to meet the ball | {key}=continue jogging")
    if text is None:
        return base
    return [{"role":"system","content":base[0]["content"]+"\n"+SPRINT_GUIDE},{"role":"user","content":text}]
