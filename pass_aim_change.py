"""Let the player reconsider a change of aim while an onside pass is winding up."""
from math import dist, hypot
from moving_offside import projection
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from sampling_protocol import MENU_SUFFIX
from tactical_context import KEYS, xy
from turnover_steps import VECTORS

SYSTEM = ("We attack right. A pass can still change target before foot contact. "
          "Preserve an onside passing option when turning could send this kick to an offside teammate. "
          "Choose one displayed button." + MENU_SUFFIX)

def pending(rows, i):
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or dist(xy(s["ours"][n]),xy(s["ball"]))*54.4>3:
        return None
    start=None
    for j in range(i-1,max(-1,i-17),-1):
        r=rows[j];z=r["state"]
        if z["score"]!=s["score"] or z["active"]!=n or z["mode"]!="normal" or z["possession"]!=[0,n]:
            break
        if r.get("reply")=="s":break
        if r.get("reply") in POWER:start=j
        elif start is not None:break
    if start is None:return None
    row=rows[start];z=row["state"];original=held_key(z)
    if not original or original!=held_key(s):return None
    pitch=receivers(z,rows[start-1]["state"] if start else None)
    key=row["reply"]
    who=receiver_on_heading(*pitch,original,POWER[key])[0]
    if who==0 or margin(z,who)>-.8 or not s["ours_active"][who]:return None
    if max(margin(s,who),projection(s,who,2))>-.5:return None
    if receiver_on_heading(*receivers(s,rows[i-1]["state"]),original,POWER[key])[0]!=who:return None
    return original,who,start

def reconsider(rows,i,requested,agreement=False):
    if requested not in KEYS:return None
    s=rows[i]["state"]
    if requested==held_key(s):return None
    route=pending(rows,i)
    if not route:return None
    original,who,start=route
    origin=xy(s["ball"]);ux,uy=VECTORS[requested];norm=hypot(ux,uy)
    for j,on in enumerate(s["ours_active"]):
        if not on or j in (s["active"],who):continue
        if max(margin(s,j),projection(s,j,3))<=0:continue
        x,y=xy(s["ours"][j]);dx,dy=x-origin[0],y-origin[1]
        distance=hypot(dx,dy)
        if distance<.04 or (ux*dx+uy*dy)/(norm*distance)<.86:continue
        if agreement and not any(r.get("steering_reply") for r in rows[start:i]):
            from aim_specificity import agreed_risky_receiver
            target=agreed_risky_receiver(rows,i,requested)
            if target is None:return None
            j=target
        return (f"The pass is queued. #{who} remains onside along your current aim. "
                f"Turning now points toward #{j}, at risk at contact. "
                f"{original}=hold aim toward #{who} through contact | {requested}=turn toward #{j}",
                requested,(original,requested))
    return None

def briefing(game,i):
    requested=game["decisions"][i].get("steering_reply")
    if requested:return reconsider(game["decisions"],i,requested,game["features"]["pass_aim_change"].get("agreement",False))

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=SYSTEM),dict(role="user",content=cue[0])]
