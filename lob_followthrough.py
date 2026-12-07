"""Offer an upfield heading while a defensive lob is still at the passer's feet."""
from math import dist, hypot
from offside_attempt import initial_request
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import metres
from moving_offside import projection

SYSTEM=("You control @ and defend the left goal. You just pressed lob. Until your foot hits the ball, "
        "the movement button can change where the lob goes. A ball back toward our penalty area gives "
        "the opponent a chance near goal. Read the direction and the space around runners. Choose one shown button."+MENU_SUFFIX)
LABEL={"6":"upfield","9":"upfield toward the top touchline","3":"upfield toward the bottom touchline"}


def offer(rows,i,key):
    if i<1 or rows[i-1]["reply"]!="h" or not initial_request(rows,i-1):return
    s=rows[i]["state"];old=rows[i-1]["state"];n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"]!=[0,n] or old["possession"]!=[0,n]
            or s["score"]!=old["score"] or s["ball"][0]>=-.18):return
    # Neutral and repeated kick buttons keep the previous movement direction.
    if key not in (*UNIT,"5","h","p","l","s","r","R","d","D"):return
    effective=key if key in UNIT else held_key(s)
    if effective not in ("1","4","7"):return
    origin=metres(s["ball"]);options=[]
    for j,on in enumerate(s["ours_active"]):
        if j in (0,n) or not on or projection(s,j,6)>-1:continue
        runner=projected(s,"ours",j,6);dx,dy=runner[0]-origin[0],runner[1]-origin[1]
        length=hypot(dx,dy)
        if dx<7 or not 10<=length<=47:continue
        gap=min(dist(runner,projected(s,"theirs",m,6)) for m,on in enumerate(s["theirs_active"]) if on)
        if gap<4:continue
        for aim in LABEL:
            u,v=UNIT[aim];along=(dx*u+dy*v)/length
            if along<.94:continue
            options.append((min(12,gap)+.11*dx+3*along,aim,gap,j))
    if not options:return
    _,aim,gap,shirt=max(options)
    text=(f"@ has requested a lob in our half. The current plan points back toward our end. "
          f"A teammate is {LABEL[aim]}, with about {gap:.0f} m of projected room. "
          f"{aim}=aim the pending lob {LABEL[aim]} | {key}={keys_for(True,True,True)[key].replace('_',' ')}")
    return dict(key=key,aim=aim,runner=shirt,text=text)


def opening(rows,i,key,event,ask):
    q=offer(rows,i,key)
    assert q and all(event[k]==v for k,v in q.items())
    return ask(SYSTEM,q["text"])
