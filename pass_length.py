"""Describe two feasible passing options from the current heading and nearby players."""
from math import hypot
from concession_risk import messages as ordinary
from passing_targets import held_key,receiver_on_heading,receivers
from tactical_context import lane_gap,xy

TACTICS=("You control @ for one tick of 11v11. The two buttons below start different passes from the current heading. "
         "Both targets are estimates. A free teammate can still be behind a blocked passing lane. "
         "Keep the ball moving, advance when the receiver can use it, and avoid turnovers near our goal. "
         "Choose one of the two displayed buttons. Their order has no tactical meaning.")


def options(rows,i,usual):
    s=rows[i]["state"];n=s["active"]
    if (usual not in ("l","h") or not n or s["mode"]!="normal" or s["possession"]!=[0,n]
            or (usual=="h" and s["ball"][0]>=0)):
        return None
    if i and rows[i-1].get("reply") in ("h","p","l","s") and rows[i-1]["state"]["active"]==n:
        return None
    heading=held_key(s)
    if heading is None:return None
    previous=rows[i-1]["state"] if i else None
    mx,my,targets=receivers(s,previous)
    opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if not targets or len(opponents)<2:return None
    offside=max(0,s["ball"][0],sorted(x for x,y in opponents)[-2])
    facts=dict(usual=usual,heading=heading,half="our" if mx<0 else "their",
               under_pressure=min(hypot(x-mx,y-my)*54.4 for x,y in opponents)<4)
    for k,power in (("p",.16),(usual,.38 if usual=="l" else .44)):
        target,x,y=receiver_on_heading(mx,my,targets,heading,power)
        length=hypot(x-mx,y-my)*54.4
        if not target or s["ours"][target][0]>offside+.002:return None
        if k=="p" and not 4<=length<=23:return None
        facts[k]=dict(receiver=target,distance=round(length,2),progress=round((x-mx)*54.4,2),
            lane=round(min(.5,lane_gap((mx,my),(x,y),opponents))*54.4,2),
            space=round(min(hypot(ox-x,oy-y) for ox,oy in opponents)*54.4,2))
    return facts


def describe(f,reverse=False):
    names={"p":"short ground pass","l":"long ground pass","h":"lofted pass"}
    def option(k):
        p=f[k];d=p["distance"];advance=p["progress"]
        distance="under 10 m" if d<10 else "10–18 m" if d<18 else "18–25 m" if d<25 else "over 25 m"
        progress="forward" if advance>4 else "back" if advance< -4 else "square"
        lane="opponent in lane" if p["lane"]<2.5 else "clear lane"
        space="marked receiver" if p["space"]<4 else "free receiver"
        return f"{k}={names[k]}, {distance} {progress}, {lane}, {space}"
    k=f["usual"];order=("p",k) if reverse else (k,"p")
    same="Same likely receiver." if f[k]["receiver"]==f["p"]["receiver"] else "Different likely receivers."
    pressure="A defender is within 4 m." if f["under_pressure"] else "@ has space."
    return f"@ carries in {f['half']} half. {pressure} {same} "+" | ".join(map(option,order))


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    if s["mode"]!="normal" or s["possession"]!=[0,s["active"]] or not s["active"]:return None
    base=ordinary(game,index);usual=base[-1]["content"].split("preference is ")[1][0]
    f=options(rows,index,usual)
    if not f:return None
    cfg=game["features"]["pass_length"]
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=describe(f,cfg.get("reverse",False)))]
