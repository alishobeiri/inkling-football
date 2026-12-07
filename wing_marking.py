"""Give Inkling the observed marking situation and two native buttons in neutral order."""
from math import dist

from concession_risk import messages as ordinary
from inside_runner import METRES,cover,inside,read as flight_read
from inward_pass_forecast import prediction
from opponent_receiver import NO_PASS
from player_context import ACTION_KEYS,KEY_TO_ACTION
from tactical_context import xy


def opportunity(game,index):
    rows=game["decisions"];s=rows[index]["state"];side,owner=s["possession"];n=s["active"]
    if not n or side==0 or s["mode"]!="normal" or not -.995<s["ball"][0]<-.12:return None
    cfg=game["features"]["wing_marking"]
    if side==-1:
        proxy=dict(game,features=dict(game["features"],inside_runner={"phase":"flight"}))
        event=flight_read(proxy,index)
    else:
        if owner==0 or abs(s["ball"][1])*83.6<15:return None
        p=prediction(rows,index,cfg)[:NO_PASS];runner=int(p.argmax())
        if not runner or p[runner]<cfg["cutoff"]:return None
        rx,ry=xy(s["theirs"][runner]);dx,dy=xy(s["theirs_direction"][runner])
        target=rx+4*dx,ry+4*dy
        if not inside(s,owner,*target):return None
        event="before",owner,runner,target
    if event is None:return None
    route=cover(s,event)
    if route is None:return None
    usual=ordinary(game,index)[1]["content"].split("preference is ")[1][0]
    if route==usual:return None
    phase,passer,runner,target=event
    me=xy(s["ours"][n]);r=xy(s["theirs"][runner]);wide=xy(s["theirs"][passer])
    nearest=min(dist(xy(pos),wide)*METRES for i,(pos,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and i not in (0,n))
    return dict(phase=phase,route=route,usual=usual,covered=nearest<6,goalside=me[0]<=r[0],
                near=dist(me,r)*METRES<=6)


def describe(f,order="neutral"):
    a,b=f["route"],f["usual"]
    options=sorted((a,b),key=ACTION_KEYS.index)
    if order=="reverse":options.reverse()
    names={k:KEY_TO_ACTION[k].replace("_"," ") for k in options}
    names.update({"5":"keep held controls","x":"release movement","r":"start sprinting"})
    opts={a:names[a]+" to mark the inside runner",b:names[b]}
    wing="Winger still has the ball. An inside pass is possible." if f["phase"]=="before" else "Ball has left the wing and is travelling toward an inside runner."
    support="A teammate is within 6 m of the winger." if f["covered"] else "Other teammates are over 6 m from the winger."
    position="goal-side of the runner" if f["goalside"] else "ahead of the runner"
    distance="within 6 m" if f["near"] else "over 6 m away"
    return f"{wing} {support} @ is {position}, {distance}. "+" | ".join(f"{k}={opts[k]}" for k in options)


def messages(game,index):
    f=opportunity(game,index)
    if f is None:return None
    return [dict(role="system",content=game["features"]["wing_marking"]["system"]),
            dict(role="user",content=describe(f))]
