"""Check the live forecasts and the nominated covering defender against actual archived first touches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist,hypot
from audit_final_receptions import OUT,folders
from match_store import load_match,save
from pass_defender_assignment import read,released
from running_ball import ball_at
from tactical_context import xy
def fixture(path):
    g=load_match(path);rows=g["decisions"];model=json.loads((OUT/"forecast.json").read_text());agg={}
    for i in range(1,len(rows)-46):
        v=read(rows,i,model)
        if not v:continue
        s=rows[i]["state"];point=xy(s["ball"]);owner=None
        for j in range(i+1,i+46):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:break
            if z["possession"][0]!=-1:
                owner=z["possession"];point=xy(z["ball"]);break
        c=agg.setdefault("switch" if v["switch"] else "hold",Counter())
        seven=ball_at(s,7);kicker=rows[i-1]["state"]["possession"][1]
        naive=min((dist(xy(p),seven),[team,idx]) for team,t in enumerate(("ours","theirs")) for idx,(p,on) in enumerate(zip(s[t],s[t+"_active"])) if on and [team,idx]!=[1,kicker])[1]
        c.update(calls=1,correct=(owner==[1,v["receiver"]]),naive=(owner==naive),actual_opponent=owner is not None and owner[0]==1)
        if owner!=[1,v["receiver"]]:continue
        length=max(.02,hypot(1+point[0],point[1]));goal_side=(point[0]-.064*(1+point[0])/length,point[1]-.064*point[1]/length)
        def gap(n):
            p=xy(s["ours"][n]);u=xy(s["ours_direction"][n]);t=min(4,j-i)
            return 54.4*dist((p[0]+t*u[0],p[1]+t*u[1]),goal_side)
        best=min((k for k,on in enumerate(s["ours_active"]) if k and on),key=gap)
        c.update(right_defender=(v["shirt"]==best),closer_in_reality=(gap(v["shirt"])+1<gap(s["active"])),
            total_error_m=54.4*dist(point,v["dest"]),total_time_error=abs((j-i)-v["eta"]))
    return agg
if __name__=="__main__":
    paths=[p for l,folder in folders() for p in sorted(folder.glob("match-*.json"))];cs={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for m in pool.map(fixture,paths):
            for k,v in m.items():cs.setdefault(k,Counter()).update(v)
    save(OUT/"incumbent-forecast-accuracy.json",dict(matches=len(paths),metrics=cs,definition="Alerts use only observations at release. Next explicitly controlled touch before a stoppage or score within 45 ticks is the comparison. The alternative receiver forecast is the nearest player other than the passer to the ball's projected position seven ticks later. Defender accuracy uses the goal-side shoulder of the observed receipt and the defenders' observable starting positions and motion."))
    print(cs,flush=True)
