"""Find when borderline short passes cost the ball before Inkling has a lead to protect."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist,log
from compare_clean_defenses import PRIOR,CURRENT
from compare_leading_offsides import OUT
from match_store import load_match,save
from offside_attempt import facts,initial_request,log_odds
from protect_lead_pass import can_turn_for_support,protecting
from tactical_context import xy
from probe_contested_outlet import BASE

def observe(args):
    path,ref=args
    calls={e["decision"] for e in json.loads(ref.read_text())["offsides"] if e["awarded_to"]==1}
    game=load_match(path);rows=game["decisions"]+[dict(state=game["final_state"])]
    cfg=game["features"]["pass_review"];out=[]
    for i,r in enumerate(rows[:-1]):
        s=r["state"]
        if r["reply"]!="p" or r.get("proposed_reply")!="p" or protecting(s) or not initial_request(rows,i):continue
        score=log_odds(facts(rows,i,"p"),cfg["model"])
        if not log(.1/.9)<=score<cfg["cut"]:continue
        n=s["active"];tag="unsolved";conceded=False
        for j in range(i+1,min(len(rows),i+56)):
            z=rows[j]["state"]
            if j-1 in calls:tag="offside";break
            if z["score"]!=s["score"] or z["mode"]!="normal":tag="stoppage";break
            if z["possession"][0]==1:tag="intercepted";break
            if z["possession"][0]==0 and z["possession"][1]!=n:tag="completed";break
            if rows[j].get("reply") in ("p","h","l","s") and initial_request(rows,j):break
        field=s["ball"][0]*54.4;pressure=min(dist(xy(s["ours"][n]),xy(p))*54.4 for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        last=rows[min(len(rows)-1,i+100)]["state"]
        out.append(dict(seed=game["seed"],tick=i,zone="own" if field<0 else "midfield" if field<=18.13 else "final_third",
                        x=round(field,1),score=s["score"],nearest=round(pressure,1),outlet=can_turn_for_support(rows,i),
                        first_outcome=tag,scored10=last["score"][0]>s["score"][0],conceded10=last["score"][1]>s["score"][1]))
    return out

def main():
    paths=[]
    for stage,arm in [(BASE/"development","guard"),(BASE/"confirmation","guard"),(PRIOR,"usual"),
                      *[(BASE.parent/n/"development","usual") for n in ("shorter-risk-window","onside-aim-agreement","onside-aim-through-contact")]]:
        for p in sorted((stage/"medium"/arm).glob("match-*.json")):
            ref=stage/"referee"/("medium-"+arm+"-"+p.name)
            if ref.exists():paths.append((p,ref))
    assert len({p.name for p,_ in paths})==len(paths)
    with ProcessPoolExecutor(max_workers=2) as pool:records=[v for rs in pool.map(observe,paths) for v in rs]
    groups={}
    for zone in ("own","midfield","final_third"):
        for has in ("all","outlet"):
            rs=[v for v in records if v["zone"]==zone and (has=="all" or v["outlet"])]
            groups[zone+"_"+has]=dict(passes=len(rs),goals_following=sum(r["scored10"] for r in rs),concessions_following=sum(r["conceded10"] for r in rs),
                outcomes=Counter(r["first_outcome"] for r in rs))
    save(OUT/"before-protecting-a-lead.json",dict(matches=len(paths),summary=groups,records=records))
    print(len(paths),groups,flush=True)
if __name__=="__main__":main()
