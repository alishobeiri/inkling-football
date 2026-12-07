"""Measure open-play pass requests and check who received each named outlet against native records."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from label_offside_attempts import OUT
from match_store import load_match,save
from offside_attempt import initial_request
from onside_passing import POWER
from reviewed_delivery import checked_route

def sample(args):
    base,level,arm,seed=args
    game=load_match(base/level/arm/f"match-{seed}.json")
    whistles={e["decision"] for e in json.loads((base/"referee"/f"{level}-{arm}-match-{seed}.json").read_text())["offsides"] if e["awarded_to"]==1}
    rows=game["decisions"]+[dict(state=game["final_state"])]
    c=Counter(matches=1,all_offsides=len(whistles))
    end=0;events=[]
    for i,row in enumerate(rows[:-1]):
        s=row["state"];k=row["reply"]
        if i>=end and k in POWER and initial_request(rows,i):
            c["pass_requests"]+=1
            for j in range(i+1,min(len(rows),i+56)):
                z=rows[j]["state"];end=j
                if j-1 in whistles:c["linked_offsides"]+=1;break
                if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==1:break
                if z["possession"][0]==0 and z["possession"][1]!=s["active"]:c["reached_teammate"]+=1;break
                if j<len(rows)-1 and rows[j].get("reply") in (*POWER,"s") and initial_request(rows,j):break
        if "pass_review" in game["features"] and row.get("proposed_reply") and row["proposed_reply"]!=k:
            c["reconsidered"]+=1
            choice=checked_route(game,i)
            if not choice:continue
            aim,shirt=choice;c["named_outlets"]+=1
            events.append(dict(seed=seed,tick=i,shirt=shirt,key=k))
            if k=="p" or rows[i+1].get("reply")=="p":c["short_pass_now_or_next"]+=1
            for j in range(i+1,min(len(rows),i+56)):
                z=rows[j]["state"]
                if j-1 in whistles:c["outlet_offside"]+=1;break
                if z["score"]!=s["score"] or z["mode"]!="normal":break
                side,n=z["possession"]
                if side==1:break
                if side==0 and n!=s["active"]:
                    c["outlet_teammate"]+=1
                    c["named_received"]+=n==shirt
                    break
    return level,arm,c

def run(folder,stage):
    base=folder/stage
    design=json.loads((folder/"design.json").read_text())
    tasks=[(base,level,a,s) for level,seeds in design["seeds"][stage].items() for a in ("usual","guard") for s in seeds]
    counts={l:{a:Counter() for a in ("usual","guard")} for l in ("hard","medium")}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for level,arm,c in pool.map(sample,tasks):counts[level][arm].update(c)
    for bymode in counts.values():
        for c in bymode.values():c["linked_offsides_per_100_requests"]=round(100*c["linked_offsides"]/c["pass_requests"],2)
    save(base/"pass-outcomes.json",counts);print(counts,flush=True)
if __name__=="__main__":run(OUT/sys.argv[1],sys.argv[2])
