"""Describe the final observed touch and preceding controls for native-confirmed offsides."""
from collections import Counter
from math import dist,hypot
from pathlib import Path
import json
import sys
from audit_referee_offsides import ROOT
from match_store import load_match, save
from moving_offside import projection
from onside_passing import POWER, margin
from passing_targets import receivers, receiver_on_heading,held_key
from tactical_context import xy

def trace(g,end):
    rows=g["decisions"]
    s=rows[end]["state"]
    # Nearest active teammate to the ball one step before the flagged touch.
    runner=min((n for n,on in enumerate(s["ours_active"]) if on),key=lambda n:dist(xy(s["ours"][n]),xy(s["ball"])))
    for t in range(end,max(0,end-75),-1):
        a=rows[t]["state"];b=rows[t-1]["state"]
        if a["mode"]!="normal" or b["score"]!=s["score"] or a["possession"][0]==1:
            break
        vx=xy(a["ball_direction"])
        if not (b["possession"][0]==0 and a["possession"][0]==-1 and hypot(*vx)*54.4>.7 and
                dist(vx,xy(b["ball_direction"]))*54.4>.45):
            continue
        n=b["possession"][1]
        if b["active"]!=n:
            return dict(category="uncontrolled passer",release=t-1,target=runner)
        buttons=[]
        for j in range(t-1,max(-1,t-26),-1):
            z=rows[j]["state"]
            if z["active"]!=n or z["possession"] not in ([0,n],[-1,-1]) or z["mode"]!=b["mode"] or z["score"]!=b["score"]:
                break
            if rows[j]["reply"] in ("p","h","l","s"):buttons.append(j)
        base=dict(release=t-1,passer=n,estimated_touch=runner,margin_before_release=round(margin(b,runner),2),
                  restart=b["mode"],tick=end)
        if not buttons:return dict(category="no recent kick button",**base)
        j=buttons[-1];k=rows[j]["reply"];z=rows[j]["state"]
        category="shot" if k=="s" else ("keeper pass" if n==0 else "outfield pass")
        aim=held_key(z)
        predicted=receiver_on_heading(*receivers(z,rows[j-1]["state"] if j else None),aim,POWER[k])[0] if aim and k in POWER else None
        return dict(category=category,**base,earliest_button=j,last_button=buttons[0],key=k,
                    estimated_recipient_at_button=predicted,margin_at_button=round(margin(z,runner),2))
    return dict(category="release unresolved",estimated_touch=runner,tick=end)

if __name__=="__main__":
    base=ROOT/"runs/hard-development"
    out=base/"onside-at-kick"
    data=[]
    for level in ("hard","medium"):
        hearings=json.loads((out/f"archived-{level}.json").read_text())
        for game in hearings:
            g=load_match(base/f"backward-lofts/development/{level}/usual/match-{game['seed']}.json")
            for e in game["offsides"]:
                if e["awarded_to"]==1:
                    data.append(dict(level=level,seed=game["seed"],**trace(g,e["decision"])))
    save(out/"archived-attacking-offside-touches.json",data)
    print(Counter(e["category"] for e in data))
    for cat in ("outfield pass","keeper pass"):
        group=[r for r in data if r["category"]==cat];print(cat,"target match",sum(r["estimated_touch"]==r["estimated_recipient_at_button"] for r in group),len(group))
        print("earliest button ages",sorted(r["release"]-r["earliest_button"] for r in group))
        print("already beyond line at button",sum(r["margin_at_button"]>0 for r in group))
