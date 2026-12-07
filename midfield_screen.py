"""Describe when a midfielder can screen the back line or relieve a centre-back."""
from math import hypot
from statistics import median

from passing_targets import held_key
from player_context import ACTION_KEYS
from tactical_context import direction, xy

METRES = 54.4
BACK = {1, 2, 3}
MIDFIELD = {4, 5, 6, 7, 8}
GUIDE = ("Defend the left goal. @ is the one player you control. In midfield, recover inside the ball "
         "and screen the gap in front of the centre-backs. If a teammate engages the carrier, cover behind. "
         "As a defender, keep the line together while a midfielder can help. Delay an isolated attacker and "
         "close a dangerous shooter or a touch you can win. Moving toward the ball can open the lane behind @. "
         "x releases movement. Choose one native button for this tick.")


def shape(s):
    side, owner = s["possession"]
    active = s["active"]
    if side != 1 or owner == 0 or not active or s["mode"] != "normal":
        return None
    ball = xy(s["ball"])
    if not -.90 < ball[0] < .12:
        return None
    roles = s["ours_roles"]
    positions = {i: xy(p) for i, (p, on) in enumerate(zip(s["ours"], s["ours_active"])) if i and on}
    mids = [i for i in positions if roles[i] in MIDFIELD]
    backs = [i for i in positions if roles[i] in BACK]
    centre = [i for i in backs if roles[i] == 1 and i != active]
    others = [i for i in backs if i != active]
    if not mids or not others or active not in positions:
        return None
    line = median(positions[i][0] for i in (centre or others))
    midfield_line = median(positions[i][0] for i in mids)
    bx, by = ball
    mx, my = positions[active]
    distance = hypot(mx-bx, my-by)*METRES
    mid = min(mids, key=lambda i: hypot(positions[i][0]-bx, positions[i][1]-by))
    near_mid = hypot(positions[mid][0]-bx, positions[mid][1]-by)*METRES
    help_distance = min(hypot(x-bx, y-by) for i, (x,y) in positions.items() if i != active)*METRES
    central_screen = any(line-.025 < x < bx and abs(y-by*(1+x)/max(.10,1+bx))*METRES<5
                         for i in mids for x,y in [positions[i]])
    return dict(role=roles[active],ball=ball,me=(mx,my),line=line,unit_gap=(midfield_line-line)*METRES,
                goal_side_mids=sum(positions[i][0]<=bx for i in mids),distance=distance,
                screened=central_screen,closest_mid_distance=near_mid,help_distance=help_distance,defenders=backs)


def briefing(s, history, allow_back_line):
    f = shape(s)
    if f is None or not 3 < f["distance"] < 20:
        return None
    role = f["role"]
    bx, by = f["ball"]
    mx, my = f["me"]
    line = f["line"]
    vx, vy = xy(s["ours_direction"][s["active"]])
    ox, oy = xy(s["theirs_direction"][s["possession"][1]])
    origin = (mx + 2*vx, my + 2*vy)
    approach = direction((bx+3*ox, by+3*oy), origin)
    menu = {}
    if role in MIDFIELD:
        # Screen between the carrier and goal, up to nine metres ahead of the centre-backs.
        # Let the usual close defending take over after the ball breaks directly through the line.
        if bx < line + .055 or (mx < bx-.045 and f["distance"]<5):
            return None
        tx = max(line+.02,min(line+.165,bx-.065))
        ty = by*(1+tx)/max(.10,1+bx)
        assignment = "screen in front of our centre-backs"
        role_name = "midfielder"
    elif allow_back_line and role in BACK:
        if bx < line+.07 or f["closest_mid_distance"]>12:
            return None
        # Stay connected to the nearest back on the inside without stepping past the ball.
        tx = min(line,bx-.055)
        team = [xy(s["ours"][i]) for i in f["defenders"] if i!=s["active"]]
        partner = min(team,key=lambda p:abs(p[1]-my))
        side = 1 if my>=partner[1] else -1
        ty = max(partner[1]-.23,min(partner[1]+.23,by*(1+tx)/max(.10,1+bx)))
        ty = max(ty,partner[1]+.085) if side==1 else min(ty,partner[1]-.085)
        assignment = "stay connected to the back line"
        role_name = "centre-back" if role==1 else "full-back"
        cooling = any(r.get("reply")=="w" for r in history if r["state"]["score"]==s["score"])
        if f["closest_mid_distance"]+1.5<f["distance"] and not cooling:
            menu["w"]="request a switch; a midfielder is closer"
    else:
        return None
    if hypot(tx-mx,ty-my)*METRES<1.5:
        cover = "x" if held_key(s) else "5"
    else:
        cover = direction((tx,ty),origin)
        if cover=="5" and held_key(s):
            cover="x"
    if approach==cover or approach=="5":
        return None
    menu[cover]=assignment
    menu[approach]="close the carrier"
    if role in MIDFIELD and held_key(s)==cover and f["distance"]>8 and "sprint" not in s["sticky"]:
        menu["r"]="sprint on the screening route"
    gap = "under 7 m" if f["unit_gap"]<7 else "7–14 m" if f["unit_gap"]<14 else "over 14 m"
    midfield = "No midfielder goal-side" if not f["goal_side_mids"] else "One midfielder goal-side" if f["goal_side_mids"]==1 else "Multiple midfielders goal-side"
    helping = "A teammate is within 4 m of their carrier." if f["help_distance"]<4 else "No teammate within 4 m of their carrier."
    lane = "A midfielder screens the central lane." if f["screened"] else "The central lane has no midfield screen."
    text = (f"@ is a {role_name}. {midfield}. Midfield to back line: {gap}. {lane} {helping} "
            + " | ".join(f"{k}={menu[k]}" for k in (*ACTION_KEYS,"w") if k in menu))
    return text, menu


def messages(game,index):
    rows=game["decisions"]
    cfg=game["features"]["midfield_screen"]
    cue=briefing(rows[index]["state"],rows[max(0,index-30):index],cfg["back_line"])
    if cue is None:
        return None
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=cue[0])]
