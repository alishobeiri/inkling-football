"""Check if an already kicked pass gives the offside runner time and an onside teammate to leave it for."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from fit_receiver_offside_risk import OUT as HIST
from match_store import load_match, save
from moving_offside import projection
from onside_passing import margin
from tactical_context import xy
import json
from pathlib import Path

SOURCE=HIST.parent/"complete-review/confirmation"
def one(path):
    game=load_match(path);rows=game["decisions"];records=[];level=path.parents[1].name
    for rec in json.loads((SOURCE/"referee"/(level+"-guard-"+path.name)).read_text())["offsides"]:
        if rec["awarded_to"]!=1:continue
        i=rec["decision"];last=rows[i]["state"];ball=xy(last["ball"])
        contact=min((dist(xy(p),ball),n) for n,(p,on) in enumerate(zip(last["ours"],last["ours_active"])) if on)[1]
        start=i
        while start>0 and rows[start]["state"]["possession"][0]==-1 and rows[start]["state"]["mode"]=="normal" and i-start<50:start-=1
        s=rows[start]["state"];v=rows[min(i,start+1)]["state"]
        case=dict(seed=game["seed"],level=level,whistle=i,shirt=contact)
        if s["possession"][0]==0 and s["mode"]=="normal" and start<i and s["possession"][1]!=contact:
            off=margin(s,contact)
            legal=[n for n,on in enumerate(s["ours_active"]) if on and n!=s["possession"][1] and max(margin(s,n),projection(s,n,1))<-.3]
            gaps=sorted((dist(ball,xy(last["ours"][n]))*54.4,n) for n in legal)
            theirs=min(dist(ball,xy(q))*54.4 for q,on in zip(last["theirs"],last["theirs_active"]) if on)
            ages=[i-j for j in range(start+1,i+1) if rows[j]["state"]["active"]==contact]
            case.update(release=start,age=i-start,off=round(off,2),switched_at=max(ages) if ages else None,
                alternate=gaps[0][1] if gaps else None,onside_gap=round(gaps[0][0],2) if gaps else None,opponent_gap=round(theirs,2))
        records.append(case)
    return records
def run():
    with ProcessPoolExecutor(max_workers=2) as p:
        rows=[r for group in p.map(one,sorted(SOURCE.glob("*/guard/match-*.json"))) for r in group]
    c=Counter(total=len(rows))
    for r in rows:
        if "off" not in r:continue
        c["seen_release"]+=1
        if r["off"]<=.3:continue
        c["clearly_beyond_line"]+=1
        if (r["switched_at"] or 0)<3:continue
        c["under_control_in_time"]+=1
        if r["onside_gap"] is None or r["onside_gap"]>10 or r["onside_gap"]>r["opponent_gap"]+2:continue
        c["inside_10m_and_competitive"]+=1
    save(HIST/"leave-for-onside-runner.json",dict(counts=c,records=rows,method="Retrospective feasibility check on native-confirmed calls. Use the closest active attacker one tick before the whistle as the candidate offender. Find the most recent observed possession and allow 0.3 m for uncertainty. Require control of the offender at least 3 native ticks before the whistle. Check whether a legal teammate was within 10 m of the observed ball and within 2 m of the closest opponent's distance. This is an upper-bound screen, not a policy test."))
    print(c)
if __name__=="__main__":run()
