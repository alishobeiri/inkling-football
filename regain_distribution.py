"""Read the first touch of a pressured defensive-third regain and find a selectable outfield outlet."""
from math import dist

from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from protected_pass import support
from tactical_context import KEYS, direction, lane_gap, xy


def opportunity(rows,i):
    if i == 0:
        return None
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=-1/3:
        return None
    # A loose ball can separate the two teams' controlled touches.
    for t in range(i-1,max(-1,i-51),-1):
        old = rows[t]["state"]
        if old["mode"]!="normal" or old["score"]!=s["score"] or old["possession"][0]==0:
            return None
        if old["possession"][0]==1:
            break
    else:
        return None
    me = xy(s["ours"][n])
    rivals = [xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    gap = min(dist(me,q) for q in rivals)*54.4
    if gap>3:
        return None
    prev=rows[i-1]["state"]
    candidate=support(s,prev)
    if candidate and candidate[2]:
        _,aim,shirt=candidate
        clear=True
    else:
        x,y,targets=receivers(s,prev)
        choices=[]
        for k in KEYS:
            j,tx,ty=receiver_on_heading(x,y,targets,k,.16)
            dest=tx,ty
            length=dist(me,dest)*54.4
            if not j or margin(s,j)>0 or direction(dest,me)!=k or length>32:
                continue
            lane=lane_gap(me,dest,rivals)*54.4
            room=min(dist(dest,q) for q in rivals)*54.4
            merit=(min(lane,8)+.6*min(room,8)+.14*(tx-x)*54.4-.15*abs(length-12)
                   +.12*(abs(ty)-abs(y))*54.4+.6*(held_key(s)==k))
            choices.append((merit,k,j))
        _,aim,shirt=max(choices,default=(None,None,None))
        clear=False
    return dict(shirt=n,target=shirt,aim=aim,clear=clear,gap=round(gap,2),wide="9" if s["ball"][1]<0 else "3")


def button(mode, t, s, first, choice):
    if (s["mode"]!="normal" or s["score"]!=first["score"] or s["active"]!=first["active"]
            or s["possession"]!=first["possession"]):
        return None
    if mode in ("boot","drive"):
        # Shoot from our third sends the ball upfield if the carrier can complete the kick.
        # A single press and a 0.3-second charge are mechanically distinct.
        charge = 1 if mode=="boot" else 3
        if t<charge:
            return "s"
        return "5" if t<=charge+3 else None
    loft=mode.startswith("clear")
    head=choice["wide"] if loft else choice["aim"]
    if head is None:
        return None
    before=1 if mode.endswith("turn") and held_key(first)!=head else 0
    if t==before:
        return "h" if loft else "p"
    if t<=before+6:
        return "5" if held_key(s)==head else head


def briefing(game,i):
    from phase_controls import options,keys_for
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    s=rows[i]["state"]
    n=s["active"]
    if s["mode"]!="normal" or not n or s["possession"]!=[0,n] or s["ball"][0]>.05:
        return None
    j=i
    while j>0 and rows[j-1]["state"]["possession"]==[0,n] and rows[j-1]["state"]["mode"]=="normal":
        if i-j>=7 or rows[j-1]["state"]["active"]!=n or rows[j-1]["state"]["score"]!=s["score"]:
            return None
        j-=1
    f=opportunity(rows,j)
    if not f:
        return None
    mode=game["features"]["regain_distribution"]["mode"]
    if mode=="open_pass":
        if not f["clear"]:
            return None
        mode="pass"
    if mode=="open_pass_else_boot":
        mode="pass" if f["clear"] else "boot"
    if mode=="pass_if_open":
        mode="pass" if f["clear"] else "clear"
    if mode.startswith("pass") and f["target"] is None:
        return None
    modes={"p":"pass","h":"clear","s":"boot"}
    first=rows[j]["state"]
    if i==j:
        base=game["features"].copy()
        del base["regain_distribution"]
        normal=messages_at(dict(game,features=base),i)[-1]["content"]
        controls=keys_for(*options(base))
        labels={k:controls[k].replace("_"," ") for k in displayed_keys(normal,controls)}
        side="upper" if f["wide"]=="9" else "lower"
        labels["h"]=f"loft toward the {side} touchline"
        if f["target"] is not None:
            labels["p"]=f"short pass toward our #{f['target']}"
        if mode in ("boot","drive"):
            labels["s"]="kick for distance upfield"
        expected=button(mode,0,s,first,f)
        if mode.endswith("turn") and expected not in modes:
            labels[expected]="set the direction for the "+("outlet pass" if mode.startswith("pass") else "wide clearance")
        outlet=(f"Short option #{f['target']} has room and a clear lane." if f["clear"] else
                "The available short outlets have limited room or a difficult passing lane.")
        order=list(labels)
        if (n+s["steps_left"])%2:
            order.reverse()
        tactic={"pass":"look for the short outlet","clear":"put the ball toward the wing",
                "boot":"kick upfield","drive":"kick upfield with power"}[mode.removesuffix("_turn")]
        return (f"We just won the ball in our defensive third. Opponent within three metres. {outlet} "
                f"In this position, {tactic}. "+" | ".join(f"{k}={labels[k]}" for k in order),
                tuple(order),"opening",expected)
    chosen=rows[j]["reply"]
    first_key=button(mode,0,first,first,f)
    play=mode if chosen==first_key else modes.get(chosen)
    if not play:
        return None
    for t in range(j+1,i+1):
        z=rows[t]["state"]
        key=button(play,t-j,z,first,f)
        if key is None:
            return None
        if t==i:
            if key in ("p","h"):
                move="play the short outlet" if key=="p" else "loft toward the wing"
                return f"Direction set. {key}={move} | 5=wait",(key,"5"),"delivery",key
            if key=="s":
                return "Clearance started. s=charge for distance | 5=release now",("s","5"),"power","s"
            if key=="5":
                return "Kick started. 5=keep the current aim | x=release direction",("5","x"),"hold","5"
            return f"Kick started. {key}=aim at the selected outlet | 5=keep current aim",(key,"5"),"aim",key
        if rows[t].get("reply")!=key:
            return None


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["regain_distribution"]["system"]),
                dict(role="user",content=cue[0])]
