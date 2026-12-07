"""Identify how accurately the visible pass-button and kick headings predict the actual ball flight."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import atan2,cos,sin,hypot,pi,degrees,dist,radians
from pathlib import Path
import json
import numpy as np
from fit_receiver_offside_risk import OUT as HIST
from pass_gauge import target
from passing_targets import held_key,receivers
from onside_passing import POWER
from offside_attempt import initial_request
from tactical_context import xy,KEYS
from match_store import load_match,save

OUT=HIST/"kick-angle"
def difference(a,b):return atan2(sin(a-b),cos(a-b))
def turn(base,current,cap=True):
    delta=difference(current,base)
    if not cap:return current
    if abs(delta)>=radians(54):return base
    return base+max(-radians(27),min(radians(27),delta))
def candidates(rows,j,k,head,ticks):
    s=rows[j]["state"];pitch=receivers(s,rows[j-1]["state"] if j else None)
    n,x,y=target(pitch,k,head,ticks,0,1.0)
    origin=xy(s["ball"])
    return n,atan2(y-origin[1],x-origin[0])
def sample(pair):
    path,ref=map(Path,pair);g=load_match(path);rows=g["decisions"];calls={r["decision"] for r in json.loads(ref.read_text())["offsides"] if r["awarded_to"]==1}
    counts=[]
    for i in range(1,len(rows)-40):
        k=rows[i]["reply"];s=rows[i]["state"];n=s["active"]
        if k not in POWER or not n or not held_key(s) or not initial_request(rows,i):continue
        release=None
        for j in range(i+1,min(i+22,len(rows))):
            p=rows[j-1]["state"];z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1:break
            v=xy(z["ball_direction"])
            if p["possession"]==[0,n] and z["possession"][0]==-1 and hypot(*v)*54.4>.65 and dist(v,xy(p["ball_direction"]))*54.4>.36:
                release=j;break
            if z["active"]!=n:break
        if release is None:continue
        first_up=i+1
        while first_up<release and rows[first_up]["reply"]==k:first_up+=1
        anchor=rows[first_up] if first_up<release else None
        end=rows[release-1];z=rows[release]["state"]
        original=held_key(s)
        def head(row,previous):
            if row is None:return previous
            u=row["reply"]
            if u in KEYS:return u
            if u=="x":return None
            return held_key(row["state"])
        at_up=head(anchor,original);final=head(end,original)
        if not at_up or not final:continue
        duration=first_up-i;flight=xy(z["ball_direction"]);angle=atan2(flight[1],flight[0])
        # Raw game steps cover ten internal dynamics ticks. Both ends of the action interval are approximate.
        _,a=candidates(rows,i,k,original,duration)
        _,b=candidates(rows,min(first_up,release-1),k,at_up,duration)
        _,c=candidates(rows,release-1,k,final,duration)
        nearest=None;flag=False
        for j in range(release,min(release+50,len(rows)-1)):
            if j in calls:flag=True;break
            q=rows[j]["state"]
            if q["score"]!=s["score"] or q["mode"]!="normal" or q["possession"][0]>=0:break
        changed=final!=original;control=z["active"]
        err={t:round(abs(degrees(difference(angle,estimate))),2) for t,estimate in
            (("button",a),("button_up",b),("contact",c),("limited_from_button",turn(a,c)),("limited_from_button_up",turn(b,c)))}
        counts.append(dict(i=i,changed=changed,offside=flag,errors=err,up_changed=original!=at_up,
            contact_late=final!=at_up,control_changed=control!=n,buttons_held=duration,flight_delay=release-i))
    return counts
def summarize(rs):
    def group(rows):
        if not rows:return {"kicks":0}
        return dict(kicks=len(rows),error={k:dict(median_deg=round(float(np.median([r["errors"][k] for r in rows])),2),
                            under_15_deg=round(np.mean([r["errors"][k]<=15 for r in rows]).item(),3)) for k in rows[0]["errors"]})
    return {label:group([r for r in rs if pred(r)]) for label,pred in (("all",lambda r:True),("changed",lambda r:r["changed"]),
            ("changed_after_button_up",lambda r:r["contact_late"]),("flagged",lambda r:r["offside"]),("flagged_with_turn",lambda r:r["offside"] and r["changed"]))}
def run():
    OUT.mkdir(exist_ok=True)
    design=json.loads((HIST/"sample.json").read_text())["groups"]
    reports={}
    for split in ("train","tune","test"):
        paths=design[split]
        with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for a in pool.map(sample,paths) for r in a]
        reports[split]=summarize(rs);print(split,reports[split]["changed_after_button_up"],flush=True)
    save(OUT/"flight-agreement.json",dict(method="Predict flight angle from visible teammate targets under the game power gauge. Compare the receiver at button press, button release and foot contact. Try the native conditional 27-degree limit from each starting estimate. Recorded ball velocity is used only for evaluation. Native contact, animation start and gauge can occur between observations.",splits=reports))
if __name__=="__main__":run()
