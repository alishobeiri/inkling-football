"""Hand pressure to a nearby teammate before the active defender leaves the line."""
from math import dist, hypot
from statistics import median

from midfield_screen import BACK, METRES
from passing_targets import held_key
from player_context import ROLES
from tactical_context import direction, xy


GUIDE = ("Use one player to press. As soon as a nearer teammate can take the carrier, hand off "
         "before dragging the current defender across the pitch. If the teammate already has the "
         "carrier covered, release movement or recover your position. Sprint and direction can "
         "carry through a switch. Check who actually got control before pressing. Delay with the "
         "last defender unless the attacker can shoot or you can win the ball.")


def geometry(s):
    side, owner = s["possession"]
    active = s["active"]
    if s["mode"] != "normal" or side != 1 or owner <= 0 or not active or not s["ours_active"][active]:
        return None
    current = {i: xy(p) for i, p in enumerate(s["ours"]) if i and s["ours_active"][i]}
    if len(current) < 2:
        return None
    carrier = xy(s["theirs"][owner])
    velocity = xy(s["theirs_direction"][owner])
    ahead = (carrier[0]+3*velocity[0], carrier[1]+3*velocity[1])
    gap = {i: METRES*dist(p, carrier) for i,p in current.items()}
    future = {}
    for i,(x,y) in current.items():
        vx,vy = xy(s["ours_direction"][i])
        future[i] = METRES*dist((x+3*vx, y+3*vy), ahead)
    other = min((i for i in current if i != active), key=gap.get)
    closest = min(current, key=gap.get)
    backs = [i for i in current if i != active and s["ours_roles"][i] in BACK]
    central = [i for i in backs if s["ours_roles"][i] == 1] or backs
    if not central:
        return None
    line = median(current[i][0] for i in central)
    centre = median(current[i][1] for i in central)
    role = s["ours_roles"][active]
    mx,my = current[active]
    # Fullbacks retain width on their own side of the centre-backs. Midfielders
    # instead screen the carrier's inside route, one line ahead of the backs.
    flank = -1 if role == 2 else 1 if role == 3 else 0
    cover_x = min(line+(.10 if role not in BACK else .015), carrier[0]-.045)
    lane = carrier[1]*max(0., 1+cover_x)/max(.1, 1+carrier[0])
    cover_y = max(lane,centre+.13) if flank==1 else min(lane,centre-.13) if flank==-1 else lane
    vx,vy = xy(s["ours_direction"][active])
    held = held_key(s)
    cover = direction((cover_x,cover_y),(mx+2*vx,my+2*vy))
    if METRES*dist((mx,my),(cover_x,cover_y)) < 1.5 or cover == "5":
        cover = "x" if held else "5"
    cover_behind = any(current[i][0] < carrier[0] and
                       abs(current[i][1]-carrier[1]*(1+current[i][0])/max(.1,1+carrier[0]))*METRES < 6
                       for i in current if i!=active)
    return dict(active=active, role=role, closest=closest, other=other, gap=gap, future=future,
                cover=cover, support=cover_behind, carrier=carrier, flank=flank, centre=centre,
                active_y=my, line=line, keeper_distance=METRES*hypot(1+carrier[0],carrier[1]))


def handoff(f):
    active, other = f["active"], f["other"]
    gap, future = f["gap"], f["future"]
    if f["carrier"][0] > .25 or gap[other] > 10:
        return None
    if gap[other] + 1.5 < gap[active] or (other == f["closest"] and
            gap[other] <= 3.5 and future[other]+.5 < future[active]):
        return "nearest"
    if (f["role"] in BACK and gap[other] <= 3.5 and gap[other] <= gap[active]+1.4 and
            future[other] < gap[other]-.3 and future[other]+.4 < future[active]):
        return "arriving"
    return None


def recent_switches(rows, index, s):
    switches=[]
    for row in reversed(rows[max(0,index-5):index]):
        old=row["state"]
        if old["mode"] != "normal" or old["score"] != s["score"] or old["possession"] != s["possession"]:
            break
        if row.get("reply") == "w":
            switches.append(old["active"])
    return switches


def messages(game, index):
    rows=game["decisions"]
    s=rows[index]["state"]
    f=geometry(s)
    pressed="pressure" in s["sticky"]
    cue=None
    if f:
        active, other = f["active"], f["other"]
        recent=recent_switches(rows,index,s)
        timing=handoff(f)
        close=f["closest"]==active and f["gap"][active]<=5
        if timing and (f["role"] in BACK or recent or pressed):
            arriving=f["future"][other]<f["gap"][other]-.25
            movement="closing" if arriving else "within tackling distance" if f["gap"][other]<2.5 else "available to engage"
            who=f"#{other} {ROLES[s['ours_roles'][other]]}"
            context=(f"{who} is closest to their carrier and {movement}." if timing=="nearest"
                     else f"@ is closest now. {who} is closing and projected to arrive first on the next touch.")
            choices=[]
            if pressed:
                choices.append("C=release @'s press")
            if active not in recent and len(recent)<3:
                choices.append(f"w=request the handoff to {who} now")
            choices.append(f"{f['cover']}=cover our {'flank' if f['flank'] else 'inside lane'}")
            if held_key(s) and f['cover']!="x":
                choices.append("x=release the held direction")
            if recent:
                context+=" Check the new shirt."
            if "sprint" in s["sticky"] and held_key(s):
                context+=" @ still has sprint and movement held."
            cue=f"@ is #{active} {ROLES[f['role']]}. {context} "+" | ".join(choices)
        elif close and (recent or pressed):
            support="A teammate covers the inside lane." if f["support"] else "The inside lane behind @ is open."
            close_key="5" if pressed else "c"
            opts=[f"{close_key}={'continue pressing' if pressed else 'press their carrier with @'}",
                  f"{f['cover']}=cover goal-side"] if f['cover']!=close_key else [f"{close_key}=continue on the current route"]
            if pressed:
                opts.append("C=release the press")
            cue=f"@ #{active} is now the closest shirt. {support} "+" | ".join(opts)
    if pressed and cue is None:
        from concession_risk import messages as usual
        ordinary=usual(game,index)[-1]["content"]
        cue="The handoff opportunity has ended. C=release @'s held press | "+ordinary
    if cue is None:
        return None
    return [dict(role="system",content=game["features"]["closest_presser"]["system"]),
            dict(role="user",content=cue)]
