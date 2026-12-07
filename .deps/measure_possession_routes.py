"""Report possession time, actual backward-pass receipts and lofts received in the middle."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import dist,hypot
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compare_possession_routes import OUT, SEEDS
from crossing_play import crossing_events
from match_store import load_match,save
from passing_reward import passing_stats
from possession_routes import read
from wing_service import read as wing_read
from delivery_aim import read as delivery_read
from escape_touch import read as escape_read
from tactical_context import xy


def route_reader(g):
    return next((reader for feature,reader in (("escape_touch",escape_read),("delivery_aim",delivery_read),("wing_service",wing_read),
                ("possession_routes",read)) if feature in g["features"]), None)

def results(g,collect_examples=False):
    rows=g["decisions"]+[dict(state=g["final_state"])]
    c=Counter()
    examples=[]
    side=None
    last_x=None
    last_score=None
    selected={}
    reader=route_reader(g)
    for i,r in enumerate(rows[:-1]):
        s=r["state"];team,n=s["possession"]
        if s["mode"]!="normal" or s["score"]!=last_score:
            side=None
        last_score=s["score"]
        if s["mode"]!="normal":continue
        if team>=0:
            c["our_control_ticks" if team==0 else "their_control_ticks"]+=1
            if side==0 and team==1:
                c["losses"]+=1
                c["own_half_losses"]+=last_x<0
            side=team;last_x=s["ball"][0]
        if reader:
            menu=reader(g,i)
            if menu:
                chosen=menu[3].get(r["reply"])
                if chosen:
                    c["buttons_"+chosen]+=1
                    selected[i]=chosen
                if collect_examples and chosen and not any(v["selected"]==chosen for v in examples):
                    examples.append(dict(seed=g["seed"],tick=i,selected=chosen,reply=r["reply"],context=menu[0]))
    p=passing_stats(g,track_retention=True)
    for tag in ("backward","square","forward"):
        for k,v in p["after_receipt"][tag].items():c[tag+"_"+k]+=v
    for k in ("attempts","completed","intercepted","unresolved"):c["pass_"+k]+=p[k]
    c["retained5"]+=sum(v["retained_5s"] for v in p["after_receipt"].values())
    c["observed5"]+=sum(v["observed_5s"] for v in p["after_receipt"].values())
    # Count actual inward ball flights. A wide button may be interrupted or become a pass down the line.
    for e in crossing_events(g):
        c["wide_loft_requests"]+=1
        start=e["cross"];s=rows[start]["state"];launched=False
        for t in range(start+1,min(len(rows),start+21)):
            a=rows[t-1]["state"];z=rows[t]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":break
            vel=xy(z["ball_direction"]);old=xy(a["ball_direction"])
            if hypot(*vel)*54.4>.85 and dist(vel,old)*54.4>.6 and a["possession"] in ([0,e["winger"]],[-1,-1]):
                launched=s["ball"][1]*vel[1]<0 and abs(vel[1])*54.4>.27
                if launched and z["ball_direction"][2]>.04:break
                launched=False
            if z["possession"][0]==1 or z["possession"][0]==0 and z["possession"][1]!=e["winger"]:break
        if not launched:continue
        c["inward_lofts"]+=1
        if "received" in e:
            end=rows[e["received"]]["state"]
            if (abs(s["ball"][1])-abs(end["ball"][1]))*83.6>=4:
                c["central_cross_receipts"]+=1
                c["striker_cross_receipts"]+=s["ours_roles"][e["recipient"]]==9
        c["central_cross_shots"]+="shot" in e
        c["cross_goals"]+="goal" in e
    last=-60
    for i,chosen in selected.items():
        if chosen not in ("turn","aim_back") or i-last<50:continue
        last=i
        c["retreat_encounters"]+=1
        start=rows[i]["state"];until=min(i+51,len(rows))
        controlled=False;lost=False
        for j in range(i+1,until):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=start["score"]:break
            if z["possession"][0]==1:
                lost=True
                break
            if j>=i+50 and z["possession"][0]==0:controlled=True
        c["retreat_lost_within_5s"]+=lost
        c["retreat_control_at_5s"]+=controlled
    return c,examples

def main(stage):
    groups={}
    for leveldir in sorted((OUT/stage).iterdir()):
        for folder in sorted(leveldir.iterdir()):
            seeds=SEEDS[stage][leveldir.name]
            paths=[folder/f"match-{s}.json" for s in seeds]
            if not all(p.is_file() for p in paths):continue
            total=Counter(); examples={}
            for path in paths:
                c,ex=results(load_match(path),True);total.update(c)
                for e in ex:examples.setdefault(e["selected"],e)
            groups.setdefault(leveldir.name,{})[folder.name]=dict(matches=len(paths),metrics=total,examples=examples)
            save(folder/"possession.json",groups[leveldir.name][folder.name])
            print(leveldir.name,folder.name,len(paths),{k:total[k] for k in ("backward_completed","retained5","observed5","own_half_losses","central_cross_receipts","central_cross_shots","cross_goals")},flush=True)
    save(OUT/(stage+"-possession.json"),groups)

if __name__=="__main__":main(sys.argv[1])
