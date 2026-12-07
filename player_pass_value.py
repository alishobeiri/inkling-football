"""Describe the passer, intended receiver and their field locations before a pass."""
from math import dist

from player_context import ROLES
from short_pass_projection import projected
from shot_preparation import metres


def area(point):
    x, y = point
    if x <= -37.9 and abs(y) <= 20.2:
        return "our penalty area"
    if x >= 37.9 and abs(y) <= 20.2:
        return "their penalty area"
    third = "our third" if x < -18.1 else "their third" if x > 18.1 else "midfield"
    if abs(y) < 11:
        return f"central in {third}"
    flank = "left" if y < 0 else "right"
    return f"{flank} {'wing' if abs(y) > 22 else 'channel'} in {third}"


def place(state, shirt, projected_receiver=False, include_role=True):
    point = projected(state,"ours",shirt,6) if projected_receiver else metres(state["ours"][shirt])
    role = ROLES[state["ours_roles"][shirt]] + ", " if include_role else ""
    return role + area(point)


def family(role):
    return ("keeper","centre back","fullback","fullback","central midfield","central midfield",
            "wide midfield","wide midfield","central midfield","forward")[role]


def features(state, target, nearest, mode):
    """Features of the attempted direction and button; all distances use pitch metres."""
    shirt, kick = target["shirt"], target["kick"]
    passer = state["active"]
    x,y = metres(state["ball"])
    rx,ry = projected(state,"ours",shirt,6)
    gain=(rx-x)/35
    end=rx/54.4
    near=float(target["aim"]==nearest)
    wide=abs(ry)/34
    point=(rx,ry)
    marker=min(dist(point,projected(state,"theirs",j,6)) for j,on in enumerate(state["theirs_active"]) if on)
    vector=[gain, wide, end, abs(y)/34, dist((x,y),point)/35, (abs(y)-abs(ry))/34,
            max(0.,1-dist(point,(54.4,0))/35), max(0.,1-dist(point,(-54.4,0))/35), min(marker,15)/10]
    for k in ("p","l","h"):
        use=float(kick==k)
        vector.extend([use, use*near,use*x/54.4,use*gain,use*wide,use*end])
    if mode=="location":
        return vector
    roles=state["ours_roles"]
    passer_role,receiver_role=roles[passer],roles[shirt]
    for f in ("keeper","centre back","fullback","central midfield","wide midfield","forward"):
        gets=float(family(receiver_role)==f)
        sends=float(family(passer_role)==f)
        vector.extend([gets,gets*end,gets*wide,gets*gain,gets*(kick=="h"),
                       sends*gain,sends*(kick=="h"),sends*near])
    vector.extend(float(receiver_role==role) for role in range(len(ROLES)))
    if mode=="identity":
        # Only contrasts among teammates with the same listed role add shirt information.
        # A lone CF cannot be distinguished from the CF role in a fixed formation.
        for n,role in enumerate(roles):
            same=[j for j,t in enumerate(roles) if t==role and state["ours_active"][j]]
            if len(same)<2 or n not in same:
                vector.extend([0.,0.,0.,0.])
                continue
            a=(float(n==shirt)-1/len(same)) if role==receiver_role else 0.
            b=(float(n==passer)-1/len(same)) if role==passer_role else 0.
            vector.extend([a,a*end,b*gain,b*(kick=="h")])
    return vector


def adjustment(vector, reference, model):
    return sum(w*(x-b) for w,x,b in zip(model["weights"],vector,reference,strict=True))
