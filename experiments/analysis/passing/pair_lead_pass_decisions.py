"""Measure the next recipient after the first changed short pass in each identical seed pair."""
import json,sys
from collections import Counter
from compare_leading_offsides import OUT,SEEDS
from match_store import load_match,save
from offside_attempt import initial_request

def outcome(rows,start,ref):
    initial=rows[start]["state"]
    for j in range(start+1,min(len(rows),start+61)):
        s=rows[j]["state"]
        if j-1 in ref:return "offside",j,None
        if s["score"]!=initial["score"]:return ("our goal" if s["score"][0]>initial["score"][0] else "their goal"),j,None
        if s["mode"]!="normal":return "stoppage",j,None
        team,shirt=s["possession"]
        if team==1:return "opponent control",j,shirt
        if team==0 and shirt!=initial["active"]:return "completed",j,shirt
    return "unresolved",None,None

def observations(stage,arm):
    base=OUT/stage;records=[]
    for seed in SEEDS[stage]:
        arms=("usual",arm)
        games={m:load_match(base/"medium"/m/f"match-{seed}.json") for m in arms}
        rows={m:g["decisions"]+[dict(state=g["final_state"])] for m,g in games.items()}
        a,b=rows.values()
        i=next((i for i,(p,q) in enumerate(zip(a[:-1],b[:-1])) if p["reply"]!=q["reply"]),None)
        if i is None:continue
        assert a[i]["state"]==b[i]["state"] and a[i]["reply"]=="p"
        refs={m:{e["decision"] for e in json.loads((base/"referee"/f"medium-{m}-match-{seed}.json").read_text())["offsides"] if e["awarded_to"]==1} for m in arms}
        outcomes={m:outcome(rs,i,refs[m]) for m,rs in rows.items()}
        records.append(dict(seed=seed,tick=i,score=a[i]["state"]["score"],shirt=a[i]["state"]["active"],old=a[i]["reply"],new=b[i]["reply"],outcomes=outcomes))
    result={m:dict(Counter(r["outcomes"][m][0] for r in records)) for m in ("usual",arm)}
    save(base/(arm+"-first-pass-outcomes.json"),dict(method="After the first changed choice in identical observations, measure the next explicit open-play reception by another teammate or opponent, native attacking offside, or stoppage within six simulated seconds. Include a follow-up pass after choosing to turn or carry.",counts=result,events=records))
    print(result,flush=True)
if __name__=="__main__":observations(*sys.argv[1:])
