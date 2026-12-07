"""Show when a sustained sprint alongside their dribbler will miss the next challenge."""
from math import dist, hypot

from passing_targets import held_key
from phase_controls import keys_for, options
from sampling_protocol import displayed_keys
from tactical_context import direction, xy

METRES = 54.4
SYSTEM = ("You control @. Our goal is on the left. Read the dribbler's path and your current run. "
          "If your sprint is carrying you alongside the play without closing the gap, change direction "
          "early enough to meet the runner or block the shot. A direction button steers while sprint stays on. "
          "Repeating sprint keeps the same heading. Choose one listed button.")


def pursuit(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    side, owner = s["possession"]
    if (i < 9 or s["mode"] != "normal" or not n or side != 1 or not owner
            or "sprint" not in s["sticky"] or not -.83 < s["ball"][0] < -.15
            or abs(s["ball"][1])*83.6 > 23):
        return None
    old = rows[i-9]["state"]
    for r in rows[i-9:i]:
        z = r["state"]
        if (z["mode"] != "normal" or z["active"] != n or z["score"] != s["score"]
                or z["possession"][0] == 0 or z["possession"][0] == 1 and z["possession"][1] != owner):
            return None
    if old["possession"] != [1,owner]:
        return None
    carrier = xy(s["theirs"][owner])
    previous = xy(old["theirs"][owner])
    me = xy(s["ours"][n])
    gap = dist(me,carrier)*METRES
    if (previous[0]-carrier[0])*METRES < 3.1 or not 2.2 < gap < 11:
        return None
    vx,vy = xy(s["ours_direction"][n])
    cx,cy = xy(s["theirs_direction"][owner])
    if vx*METRES > -.24 or cx*METRES > -.24:
        return None
    # Compare extrapolated positions in metres over the next 0.8 seconds.
    # Require an already failing pursuit despite a sustained run by the same defender.
    closest = min(hypot(me[0]-carrier[0]+t*(vx-cx),me[1]-carrier[1]+t*(vy-cy))*METRES
                  for t in range(1,9))
    if closest < 2.1 or dist(xy(old["ours"][n]),previous)*METRES > gap+1:
        return None
    other = min(dist(xy(p),carrier)*METRES for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"]))
                if j not in (0,n) and on)
    if other < min(2.4,gap-2):
        return None
    return me,carrier,(vx,vy),(cx,cy)


def briefing(game,i):
    from player_context import messages_at
    rows = game["decisions"]
    found = pursuit(rows,i)
    if found is None:
        return None
    s = rows[i]["state"]
    me,carrier,(vx,vy),(cx,cy) = found
    fs = game["features"].copy()
    cfg = fs.pop("dribble_pursuit")
    # Account for current momentum before aiming. Farther defenders need more lead.
    ticks = min(14,max(5,round(dist(me,carrier)*METRES/.68)))
    target = (carrier[0]+ticks*cx,carrier[1]+ticks*cy)
    if cfg["mode"] == "block":
        keeper_y = xy(s["ours"][0])[1]
        # Cover a point three metres down the carrier's line to the less-covered post.
        post = (-1.,-.055 if keeper_y >= 0 else .055)
        depth = min(1,3/(METRES*max(.01,dist(target,post))))
        target = (target[0]+depth*(post[0]-target[0]),target[1]+depth*(post[1]-target[1]))
    aim = direction(target,(me[0]+2*vx,me[1]+2*vy))
    if aim in ("5",held_key(s)):
        return None
    standard = messages_at(dict(game,features=fs),i)[-1]["content"]
    if "preference is " not in standard:
        return None
    normal = standard.split("preference is ",1)[1][0]
    controls = keys_for(*options(fs))
    if normal not in ("r","5",held_key(s)) or normal not in displayed_keys(standard,controls):
        return None
    labels = {normal:"continue the current sprint",aim:("steer across the dribbler's path" if cfg["mode"]=="meet"
                                                       else "steer between the dribbler and the open side of goal")}
    msg = ("Their dribbler is gaining ground in our half. @ is sprinting alongside. "
           "At current speeds your run stays outside tackling distance. "
           +" | ".join(f"{k}={v}" for k,v in sorted(labels.items())))
    return msg,normal,tuple(labels)


def messages(game,i):
    b = briefing(game,i)
    if b:
        return [dict(role="system",content=game["features"]["dribble_pursuit"]["system"]),
                dict(role="user",content=b[0])]
