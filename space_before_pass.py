"""Compare a covered pass with a short carry or holding the ball while leading."""
from math import dist

from offside_attempt import initial_request
from onside_passing import POWER
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import metres

SYSTEM = ("You control @. Attack the right goal. When leading, keep possession and look for a good "
          "chance to score. Compare the pressure on the carrier with the pressure a pass will encounter. "
          "Direction and sprint stay held until changed. Choose one shown button." + MENU_SUFFIX)
LABELS = keys_for(True, True, True)


def routes(s, key):
    n = s["active"]
    head = held_key(s)
    if not n or key not in POWER or head not in UNIT or s["score"][0] <= s["score"][1]:
        return
    if s["mode"] != "normal" or s["possession"] != [0,n] or s["ball"][2] > .8:
        return
    origin = metres(s["ours"][n])
    if not -36 < origin[0] < 34 or dist(origin,metres(s["ball"])) > 2.2:
        return
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on]
    def gap(point,ticks):
        return min(dist(point,projected(s,"theirs",j,ticks)) for j in opponents)
    room = gap(origin,0)
    if room < 5:
        return
    _, receiver, _ = ranked_receivers(s,head,6,54.4*POWER[key])[0]
    end = projected(s,"ours",receiver,6)
    mark = gap(end,6)
    lane = min(gap(tuple(a+f*(b-a) for a,b in zip(origin,end)),6*f) for f in (.25,.5,.75))
    if mark > 3.5 and (key == "h" or lane > 2):
        return
    # Evaluate one additional touch in every legal direction, accounting for the first step of inertia.
    start = projected(s,"ours",n,1)
    candidates = []
    for direction,(dx,dy) in UNIT.items():
        dest = (start[0]+3.5*dx, start[1]+3.5*dy)
        if not -39 < dest[0] < 46 or abs(dest[1]) > 31:
            continue
        middle = tuple((a+b)/2 for a,b in zip(start,dest))
        free = min(gap(middle,3),gap(dest,6))
        if free >= 4:
            score = min(10,free) + 1.0*dx + .4*(head==direction)
            candidates.append((score,direction,free))
    if not candidates:
        return
    _,carry,carry_room = max(candidates)
    return dict(receiver=receiver,mark=mark,lane=lane,room=room,carry=carry,carry_room=carry_room)


def choice(rows,i,key,mode):
    if key not in POWER:
        return
    s = rows[i]["state"]
    for j in range(i-1,max(-1,i-11),-1):
        r=rows[j]; old=r["state"]
        if old["active"]!=s["active"] or old["possession"]!=s["possession"] or old["score"]!=s["score"] or s["mode"]!=old["mode"]:
            break
        tag=r.get("target_comparison",{})
        if tag.get("space_before_pass")=="start":
            move=tag["move"]
            if (i-j>6 or r["reply"]!=move or any(q["reply"] not in (move,"5") for q in rows[j+1:i])
                    or key not in POWER or not initial_request(rows,i)):
                return
            alternative="5" if move=="x" or held_key(s)==move else move
            origin=metres(s["ours"][s["active"]])
            room=min(dist(origin,projected(s,"theirs",k,2)) for k,on in enumerate(s["theirs_active"]) if on)
            if room<3.5:
                return
            label="wait for support" if move=="x" else "continue carrying into space"
            return (f"@ kept possession. Nearest projected opponent {room:.0f} m away. "
                    f"{alternative}={label} | {key}={LABELS[key].replace('_',' ')} now",
                    dict(space_before_pass="follow",start=j,original=key))
    if not initial_request(rows,i):
        return
    f=routes(s,key)
    if not f:
        return
    n=s["active"];move=f["carry"] if mode=="carry" else "x"
    option=(f"carry {LABELS[move].replace('_',' ')} into {f['carry_room']:.0f} m of projected space"
            if mode=="carry" else "release direction and wait for a teammate to move")
    pass_label=LABELS[key].replace("_"," ")
    text=(f"We lead {s['score'][0]}-{s['score'][1]}. @ #{n} has {f['room']:.0f} m of room. "
          f"A {pass_label} on this heading is likely aimed at #{f['receiver']}, "
          f"with a marker projected {f['mark']:.0f} m away. ")
    if key!="h":
        text+=f"Nearest projected defender along the passing lane {f['lane']:.0f} m. "
    return (text+f"{move}={option} | {key}=play the {pass_label} now",
            dict(space_before_pass="start",original=key,move=move,receiver=f["receiver"]))
