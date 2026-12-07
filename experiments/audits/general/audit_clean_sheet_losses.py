"""Trace the observed cause and available intervention before each concession by the frozen player."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
import json

from compare_dribble_pursuit import ROOT
from contested_outlet import first
from match_store import load_match,save
from probe_contested_outlet import BASE,OFFICIAL,OUT
from review_loft_concessions import origin
from tactical_context import xy

def inspect(job):
    level,path=job
    g=load_match(path);assert g["finished"] and g["frames"]==3001
    rows=g["decisions"]+[dict(state=g["final_state"])]
    result=[]
    for t in range(1,len(rows)):
        if rows[t]["state"]["score"][1]==rows[t-1]["state"]["score"][1]:continue
        o=origin(rows,t);j=o["tick"];s=rows[j]["state"];n=s["active"];k=o["kind"]
        e=dict(seed=g["seed"],file=str(path),level=level,tick=t,origin=o,lead_ticks=t-j,after=rows[t]["state"]["score"])
        if k.endswith("turnover"):
            start=j
            while start and start>max(0,j-80):
                z=rows[start-1]["state"]
                if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1:break
                start-=1
            begin=next((u for u in range(j,start-1,-1) if rows[u]["state"]["active"]!=n),start-1)+1
            old=xy(s["ball_direction"])
            after=rows[j+1]["state"];v=xy(after["ball_direction"])
            kicks=[(u,rows[u]["reply"]) for u in range(begin,j+1) if rows[u].get("reply") in ("p","h","l","s")]
            next_opp=next((u for u in range(j+1,t) if rows[u]["state"]["possession"][0]==1),None)
            gain=rows[next_opp]["state"] if next_opp else None
            travel=round(54.4*dist(xy(s["ball"]),xy(gain["ball"])),1) if gain else None
            e.update(last_kick=kicks[-1] if kicks else None,first_kick=kicks[0] if kicks else None,
                     nearest_marker_m=round(54.4*min(dist(xy(s["ours"][n]),xy(q)) for q,a in zip(s["theirs"],s["theirs_active"]) if a),1),
                     last_carrier_was_controlled=(s["possession"]==[0,n]),travel_to_turnover_m=travel,
                     launch_speed=round(54.4*hypot(*v),2),launch_accel=round(54.4*dist(old,v),2),
                     controllable_ball=any(first(rows,u) for u in range(max(start-12,j-45,0),j+1)),last_spell_start=start)
        result.append(e)
    assert len(result)==g["score"][1]
    return level,g["seed"],g["score"],result
def run():
    folders=[("medium",OFFICIAL)]
    for label in ("development","confirmation"):
        for level in ("medium","hard"):folders.append((level,BASE/label/level/"guard"))
    for level in ("medium","hard"):folders.append((level,BASE.parent/"shorter-risk-window/development"/level/"usual"))
    canonical=json.loads((OFFICIAL/"features.json").read_text())
    paths=[];seen=set()
    for l,base in folders:
        assert json.loads((base/"features.json").read_text())==canonical
        assert (base/"sampler-checkpoint.txt").read_text()==(OFFICIAL/"sampler-checkpoint.txt").read_text()
        assert (base/"tactics.txt").read_text()==(OFFICIAL/"tactics.txt").read_text()
        for p in sorted(base.glob("match-*.json")):
            assert (l,p.name) not in seen
            seen.add((l,p.name));paths.append((l,p))
    with ProcessPoolExecutor(max_workers=4) as pool:results=list(pool.map(inspect,paths))
    cases=[e for _,_,_,rows in results for e in rows];summary={}
    for level in ("medium","hard","all"):
        grp=[v for l,_,v,_ in results if level=="all" or level==l]
        goals=[e for e in cases if level=="all" or e["level"]==level]
        losses=[e for e in goals if e["origin"]["kind"]=="own_half_turnover"]
        summary[level]=dict(fixtures=len(grp),gf=sum(s[0] for s in grp),ga=len(goals),clean_wins=sum(a>0 and b==0 for a,b in grp),
                  origins=Counter(e["origin"]["kind"] for e in goals),own_half_contest=sum(e["controllable_ball"] for e in losses),
                  own_half_last_kick=Counter(e["last_kick"][1] if e["last_kick"] else "none" for e in losses),
                  short_loss=sum(e["travel_to_turnover_m"] is not None and e["travel_to_turnover_m"]<3 for e in losses))
    save(OUT/"frozen-concessions.json",dict(summary=summary,cases=cases));print(summary,flush=True)
if __name__=="__main__":run()
