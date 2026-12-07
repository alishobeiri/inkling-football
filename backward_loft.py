"""Read a proposed loft or a pass changing direction during the kick, relative to our own goal."""
from math import dist

from onside_passing import margin
from outlet_windup import windup
from passing_targets import held_key,receiver_on_heading,receivers
from phase_controls import keys_for,options
from possession_routes import rival_positions
from sampling_protocol import MENU_SUFFIX,displayed_keys
from tactical_context import KEYS,direction,lane_gap,xy

SYSTEM = ("You control @. We defend the left goal. An unnecessary lob back can bounce beyond the "
          "receiver and into our goal. For a return pass, use a clear ground lane to a teammate's feet. "
          "Under pressure, turn or clear away toward a touchline. Keep a pass aimed through foot contact. "
          "Cross from the wing when there is a runner in their box. Choose one displayed action." + MENU_SUFFIX)
BACK = "147"
M = 54.4


def queued(rows,i):
    s=rows[i]["state"]
    for j in range(i-1,max(-1,i-14),-1):
        r=rows[j]
        z=r["state"]
        if (z["score"]!=s["score"] or z["mode"]!="normal" or z["active"]!=s["active"]
                or z["possession"]!=s["possession"]):
            break
    else:
        j=max(-1,i-14)
    start=max(0,j+1)
    kicks=[t for t in range(start,i) if rows[t].get("reply") in ("p","l","h","s")]
    if not kicks:return None
    first=kicks[0]
    if rows[first]["reply"] not in ("p","l"):return None
    aim=held_key(rows[first]["state"])
    if aim is None or aim in BACK:return None
    return aim if windup([r["state"] for r in rows[first:i+1]],s["active"]) else None


def keeper_closing(s):
    if s["active"]!=0 or s["ball"][0]>-.63 or abs(s["ball"][1])*83.6>16:return False
    x,y=xy(s["ours"][0])
    vx,vy=xy(s["ours_direction"][0])
    for p,v,on in zip(s["theirs"],s["theirs_direction"],s["theirs_active"]):
        if not on:continue
        tx,ty=xy(p)
        ux,uy=xy(v)
        if min(dist((x+t*vx,y+t*vy),(tx+t*ux,ty+t*uy))*M for t in (0,3,6,9))<4:
            return True
    return False


def ground_outlets(s,previous):
    x,y,targets=receivers(s,previous)
    worlds=rival_positions(s)
    result={}
    for k in KEYS:
        n,px,py=receiver_on_heading(x,y,targets,k,.16)
        length=dist((x,y),(px,py))*M
        if (not n or not 4<=length<=23 or direction((px,py),(x,y))!=k
                or px<-.75 and abs(py)*M<13 or margin(s,n)>-.2):continue
        room=min(dist((px,py),q)*M for world in worlds for q in world)
        lane=min(lane_gap((x,y),(px,py),world)*M for world in worlds)
        if room>=3.5 and lane>=2:
            result[k]=(min(room,8)+min(lane,6)+.08*(px-x)*M-.05*length,n)
    return result


def briefing(game,i):
    from player_context import messages_at
    rows=game["decisions"]
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["possession"]!=[0,s["active"]]:return None
    fs=game["features"].copy()
    cfg=fs.pop("backward_loft")
    head=held_key(s)
    closing=keeper_closing(s)
    aim=queued(rows,i) if cfg["mode"]=="ground_aim" and s["ball"][0]<0 and i else None
    backward=head in tuple(BACK)
    if not (backward or aim or closing):return None
    mode=cfg["mode"]
    if mode in ("keeper_only","to_keeper","both_keepers"):
        if s["active"]==0:
            if mode=="to_keeper" or not closing:return None
        else:
            if mode=="keeper_only" or not backward or s["ball"][0]>.15:return None
            previous=rows[i-1]["state"] if i else None
            receiver,x,y=receiver_on_heading(*receivers(s,previous),head,.44)
            if receiver!=0 or (1+x)*M>12 or abs(y)*M>9:return None
    normal=messages_at(dict(game,features=fs),i)[-1]["content"]
    keys=displayed_keys(normal,keys_for(*options(fs)))
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
    if mode in ("keeper_only","to_keeper","both_keepers") and usual!="h":return None
    labels={k:a.replace("_"," ") for k,a in keys.items()}
    if aim and (any(k in BACK for k in keys) or backward and any(k in "plh5" for k in keys)):
        # The kick is already queued. Even a movement button can redirect it before contact.
        labels={k:v for k,v in labels.items() if k not in BACK+"phls" and not (backward and k in "5rR")}
        labels[aim]="keep the original passing direction through contact"
        text="Your pass is already queued in our half. Turning back now can redirect it toward our goal."
    elif "h" in keys and (closing or backward):
        previous=rows[i-1]["state"] if i else None
        x,y,targets=receivers(s,previous)
        if backward:
            target,px,py=receiver_on_heading(x,y,targets,head,.44)
            # Preserve inward crosses and lofts serving a runner ahead of the carrier.
            if target and ((x>.44 and abs(y)*M>12 and px>.59 and abs(py)*M<16) or px>=x-.035):
                return None
        labels.pop("h")
        safe=ground_outlets(s,previous)
        if head in safe:
            labels["p"]=f"short pass to the feet of open #{safe[head][1]}"
        if safe:
            k=max(safe,key=lambda h:safe[h][0])
            if k!=head:labels[k]=f"turn toward open #{safe[k][1]} for a ground pass"
        if backward:
            if "l" in labels:del labels["l"]
            if "p" in labels and head not in safe:del labels["p"]
        if not labels:
            labels["9" if y<0 else "3"]="turn upfield toward the touchline"
        text=("Their runner is closing our goalkeeper before a loft can be released."
              if closing else "The loft would go backward toward our own end.")
    else:return None
    # Keep the observation concise. Inkling sees its original alternatives wherever they remain viable.
    msg=text+" "+" | ".join(f"{k}={v}" for k,v in sorted(labels.items()))
    return msg,usual,tuple(labels)


def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["backward_loft"]["system"]),dict(role="user",content=cue[0])]
