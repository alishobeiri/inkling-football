"""Cover the inside runner before a likely inward pass without vacating the back line."""
from math import dist

from concession_risk import messages as ordinary
from inside_runner import METRES,cover,inside
from inward_pass_forecast import prediction
from midfield_screen import BACK
from opponent_receiver import NO_PASS
from player_context import KEY_TO_ACTION
from tactical_context import direction,xy

GUIDE=("The opponent has the ball on the wing. @ is your one controlled player. When another defender "
       "can contain the winger, close the route to the inside runner and protect the centre. A forecast "
       "is uncertain. Take one step at a time and reassess the movement you already have held.")


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"];side,carrier=s["possession"]
    active=s["active"];bx,by=xy(s["ball"])
    if (side!=1 or not carrier or not active or s["mode"]!="normal" or
            not -.995<bx<-.12 or abs(by)*METRES<15):return None
    cfg=game["features"]["winger_cover"];p=prediction(rows,index,cfg)[:NO_PASS]
    runner=int(p.argmax())
    if not runner or p[runner]<cfg["cutoff"]:return None
    rx,ry=xy(s["theirs"][runner]);dx,dy=xy(s["theirs_direction"][runner])
    target=rx+4*dx,ry+4*dy
    if not inside(s,carrier,*target):return None
    route=cover(s,("before",carrier,runner,target))
    if route is None:return None
    mx,my=xy(s["ours"][active]);ux,uy=xy(s["ours_direction"][active])
    if cfg["mode"]=="line" and s["ours_roles"][active] in BACK:
        # Other defenders define the line. Permit a lateral shift with at most two
        # metres of upfield movement, and retain room to drop with a through run.
        other=sorted(xy(pos)[0] for n,pos in enumerate(s["ours"]) if n not in (0,active)
                     and s["ours_active"][n] and s["ours_roles"][n] in BACK)
        if not other:return None
        centre=other[len(other)//2]
        tx=min(mx+2/METRES,max(centre-2/METRES,min(centre+2/METRES,target[0]-2/METRES)))
        ty=target[1]-1/METRES*(1 if target[1]>0 else -1)
        route=direction((tx,ty),(mx+2*ux,my+2*uy))
        if route=="5" or dist((mx,my),(tx,ty))*METRES<1.25:return None
    if route in ("x","5"):return None
    base=ordinary(game,index)[1]["content"].split("preference is ")[1][0]
    if base==route:return None
    a=("shift across with the back line" if cfg["mode"]=="line" and s["ours_roles"][active] in BACK else
       "recover goal-side of the inside runner")
    gap=dist((mx,my),target)*METRES
    gap_text="within 6 metres" if gap<6 else "6 to 10 metres away" if gap<10 else "over 10 metres away"
    text=(f"The winger has the ball. A teammate can contain him. An inside runner {gap_text} could receive soon. "
          f"{route}={KEY_TO_ACTION[route].replace('_',' ')} to {a} | {base}={KEY_TO_ACTION[base].replace('_',' ')}")
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
