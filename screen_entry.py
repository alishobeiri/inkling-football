"""Defend the passing route into danger while the carrier is still outside it."""
from math import dist, hypot

from closest_presser import BACK, METRES, geometry
from cover_band import decision as ordinary
from danger_press import cover_route, danger
from opponent_receiver import NO_PASS, encode, probabilities, weights
from passing_targets import held_key
from tactical_context import direction, xy


def entry(s,f,model):
    bx,by=f["carrier"]
    if not .30<(1+bx)<.95:
        return None
    x,mask=encode(s)
    estimates=probabilities(x,mask,weights(model["path"],model["sha256"]))
    receiver=int(estimates[:NO_PASS].argmax())
    if receiver==0 or estimates[receiver]<.23:
        return None
    rx,ry=xy(s["theirs"][receiver]);vx,vy=xy(s["theirs_direction"][receiver])
    rx+=4*vx;ry+=4*vy
    if rx>=bx-.04 or (1+rx)*METRES>26 or abs(ry)*METRES>18:
        return None
    # Meet the pass on its route. Each outfielder is compared against that
    # point so several players are not directed to leave their covering lanes.
    px=rx+.24*(bx-rx);py=ry+.24*(by-ry)
    choices=[]
    for i,pos in enumerate(s["ours"]):
        if not i or not s["ours_active"][i]:continue
        mx,my=xy(pos)
        if s["ours_roles"][i] in BACK and px>f["line"]+.105:continue
        choices.append((dist((mx,my),(px,py)),i))
    if not choices:return None
    distance,player=min(choices)
    if player!=f["active"] or distance*METRES>9:
        return None
    mx,my=xy(s["ours"][player]);ux,uy=xy(s["ours_direction"][player])
    key=direction((px,py),(mx+ux,my+uy)) if distance*METRES>1 else "x" if held_key(s) else "5"
    return key,receiver


def decision(game,index):
    s=game["decisions"][index]["state"];f=geometry(s)
    if f is None or danger(s,f["carrier"]):
        return ordinary(game,index)
    read=entry(s,f,game["features"]["danger_press"]["receiver"])
    if read is None:return ordinary(game,index)
    key,receiver=read
    cover,stop,_,assignment,_=cover_route(s,f)
    opts={key:"block the passing lane into danger"}
    opts.setdefault(cover,assignment);opts.setdefault(stop,"hold the lane")
    text=(f"Their carrier is outside danger. Opponent #{receiver} may receive inside. "
          "@ is best placed to screen that pass. "+" | ".join(f"{k}={v}" for k,v in opts.items()))
    return ("shape",opts,text),[dict(role="system",content=game["features"]["danger_press"]["system"]),
                                dict(role="user",content=text)]


def briefing(game,index):
    return decision(game,index)[0]


def messages(game,index):
    return decision(game,index)[1]
