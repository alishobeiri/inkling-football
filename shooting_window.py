"""Visible geometry for comparing a first-time shot with carrying closer to goal."""
from math import atan2, hypot, pi, cos

from passing_targets import held_key
from tactical_context import KEYS, direction, lane_gap, xy


def eligible(s):
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"] != [0,n]:
        return False
    x,y = xy(s["ours"][n])
    return .45<x<.985 and abs(y)<.40


def geometry(s):
    pos = xy(s["ours"][s["active"]])
    x,y = pos
    kx,ky = xy(s["theirs"][0])
    target = (.97,0)
    bearing = direction(target,pos)
    held = held_key(s)
    angle = atan2(-y,1-x)
    alignment = cos(KEYS.index(held)*pi/4-angle) if held and held in KEYS else 0.
    opponents = [xy(p) for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i]]
    near = min((hypot(x-ox,y-oy) for ox,oy in opponents),default=2.)
    gap = hypot(1-x,y)
    tx,ty = x+.12*(1-x)/max(gap,.01),y-.12*y/max(gap,.01)
    across = abs(ky-y*(1-kx)/max(.015,1-x))
    return dict(x=x, width=abs(y), distance=gap, keeper_out=1-kx, keeper_gap=hypot(kx-x,ky-y),
                keeper_offset=across, pressure=near, shot_lane=lane_gap(pos,(1,0),opponents),
                carry_lane=lane_gap(pos,(tx,ty),opponents),alignment=alignment,carry=bearing)


def messages(game,index):
    from player_context import messages_at
    rows = game["decisions"]
    s = rows[index]["state"]
    features = game["features"].copy()
    cfg = features.pop("shooting_window")
    base = messages_at(dict(game,features=features),index)
    if not eligible(s):
        return base
    g = geometry(s)
    rule = cfg["rule"]
    if rule["plan"]=="drive" and index>=2:
        start, second = rows[index-2:index]
        witness = start["state"]
        if (eligible(witness) and witness["active"]==s["active"] and
                second["state"]["possession"] == s["possession"] == witness["possession"] and
                second["state"]["active"] == s["active"] and second["state"]["mode"]=="normal"):
            first = geometry(witness)
            if ((first[rule["field"]] <= rule["threshold"]) == rule["below"] and
                    start.get("reply")==first["carry"] and second.get("reply") in KEYS):
                text = f"@ has had two decisions to carry closer. s=finish this move now | {g['carry']}=take another touch"
                return [base[0],{"role":"user","content":text}]
    if (g[rule["field"]] <= rule["threshold"]) != rule["below"]:
        return base
    if index and rows[index-1].get("reply")=="s" and rows[index-1]["state"]["active"]==s["active"]:
        return base
    near = "within about 13 metres of goal" if g["distance"]<.24 else "more than 13 metres out"
    options = f"s=shoot from here | {g['carry']}=take the ball closer to goal"
    text = f"@ is {near}. {rule['advice']} {options}"
    return [base[0],{"role":"user","content":text}]
