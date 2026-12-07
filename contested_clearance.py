"""Read an incoming ball in our half before an opponent and @ reach it together."""
from math import dist

from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import xy

M = 54.4
SYSTEM = ("We defend the left goal. @ and an opponent are racing for the same ball. "
          "Read the flight before the first touch. When there is no time to turn, a first-time "
          "clearance upfield can get the ball away. A slide can knock away a low ball in reach "
          "outside the box. If the ball can be controlled, stay on your feet and play out. "
          "Choose one displayed button." + MENU_SUFFIX)


def contest(s):
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["possession"][0] != -1
            or not -.94 < s["ball"][0] < -.10 or abs(s["ball"][1])*83.6 > 27):
        return None
    bx, by = xy(s["ball"])
    vx, vy = xy(s["ball_direction"])
    if vx*M > -.30 or s["ball"][2] > 3.7:
        return None
    me = xy(s["ours"][n])
    u, v = xy(s["ours_direction"][n])
    if u*M > -.16 or dist(me, (bx, by))*M > 8:
        return None
    # A low ball or a descending ball can reach @ within the next half second.
    # Check opponents and the defender against the same point at the same time.
    attackers = [(xy(p), xy(w)) for p,w,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]) if on]
    if not attackers:
        return None
    for t in (0,1,2,3,4,5):
        height = s["ball"][2] + t*s["ball_direction"][2] - .04*t*t
        if height > 2.4:
            continue
        point = (bx+t*vx, by+t*vy)
        ours = dist((me[0]+t*u,me[1]+t*v),point)*M
        if ours > 2.1:
            continue
        rival = min(dist((x+t*dx,y+t*dy),point)*M for (x,y),(dx,dy) in attackers)
        if rival <= 2.7:
            return t, height, point
    return None


def first(rows, i):
    found = contest(rows[i]["state"])
    if found is None:
        return None
    s = rows[i]["state"]
    for j in range(i-1,max(-1,i-20),-1):
        z = rows[j]["state"]
        if z["score"] != s["score"] or z["mode"] != "normal" or z["active"] != s["active"] or z["possession"][0] != -1:
            break
        if contest(z) is not None:
            return None
    return found


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    found=first(rows,i)
    if found is None:
        return None
    t,height,(px,py)=found
    fs=game["features"].copy()
    mode=fs.pop("contested_clearance")["mode"]
    if mode=="fast_clear" and rows[i]["state"]["ball_direction"][0]*M>=-.9:
        return None
    base=messages_at(dict(game,features=fs),i)[-1]["content"]
    available=displayed_keys(base,keys_for(*options(fs)))
    usual=base.split("preference is ",1)[1][0] if "preference is " in base else next(iter(available))
    if mode=="slide":
        s=rows[i]["state"]
        if height>.85 or t>3 or (1+px)*M<18 and abs(py)*M<21 or s["ball"][0]<s["ours"][s["active"]][0]-.07:
            return None
        key,label="t","slide to the loose ball before their runner"
    elif mode=="control":
        if "sprint" not in rows[i]["state"]["sticky"]:
            return None
        key,label="R","ease off sprint to control the first touch"
    else:
        key,label="s","attempt a first-time clearance upfield"
    if usual==key:
        return None
    text=("A through ball is reaching @ and their runner together in our half. "
          +f"{usual}={available[usual].replace('_',' ')} | {key}={label}")
    return text,usual,(usual,key)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["contested_clearance"]["system"]),dict(role="user",content=cue[0])]
