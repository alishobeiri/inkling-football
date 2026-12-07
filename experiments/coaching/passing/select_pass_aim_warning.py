"""Freeze a more specific warning using old pass outcomes, then test on untouched archive seeds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,sys
from compare_onside_aim import OUT
from probe_contested_outlet import BASE
from pass_aim_change import reconsider
from aim_specificity import conditions
from match_store import load_match,save
from onside_passing import POWER
DEST=OUT/"specific-warning"

def one(job):
    folder,arm,path=job
    g=load_match(path);level=path.parents[1].name;rows=g["decisions"]
    events=json.loads((folder/"referee"/(level+"-"+arm+"-"+path.name)).read_text())["offsides"]
    whistles={e["decision"] for e in events if e["awarded_to"]==1}
    records=[];next_pass=0
    for i,r in enumerate(rows):
        k=r["reply"]
        if i<next_pass or not reconsider(rows,i,k):continue
        s=r["state"];result="unresolved";end=i
        for j in range(i,min(len(rows)-1,i+66)):
            end=j;z=rows[j+1]["state"]
            if j in whistles:result="offside";break
            if z["score"]!=s["score"] or z["mode"]!="normal":break
            if z["possession"][0]==1:result="opponent";break
            if z["possession"][0]==0 and z["possession"][1]!=s["active"]:result="teammate";break
            if j>i and j-i>=16 and rows[j]["reply"] in (*POWER,"s"):break
        next_pass=end+1
        records.append(dict(level=level,seed=g["seed"],tick=i,result=result,flags=conditions(rows,i,k)))
    return records

def measure(records,key=None):
    chosen=[r for r in records if key is None or r["flags"][key]]
    return dict(n=len(chosen),matches=len({(r["seed"],r["level"]) for r in chosen}),**{k:sum(r["result"]==k for r in chosen) for k in ("offside","teammate","opponent")})
def good(b,v):
    return (v["offside"]>=max(3,b["offside"]*.40) and v["matches"]>=5
            and v["n"]<=.65*b["n"] and v["offside"]/v["n"]>=1.45*b["offside"]/b["n"]
            and v["teammate"]/v["n"]<=b["teammate"]/b["n"])
def run(stage):
    DEST.mkdir(exist_ok=True)
    sets=[(BASE/"confirmation","guard"),(BASE/"development","guard")] if stage=="train" else [(BASE.parent/"shorter-risk-window/development","usual")]
    tasks=[(f,arm,p) for f,arm in sets for p in sorted(f.glob("*/"+arm+"/match-*.json"))]
    assert len(tasks)==(90 if stage=="train" else 30)
    with ProcessPoolExecutor(max_workers=3) as pool:rows=[r for group in pool.map(one,tasks) for r in group]
    base=measure(rows);report={}
    if stage=="train":
        report={k:measure(rows,k) for k in rows[0]["flags"]}
        opts=[k for k,v in report.items() if good(base,v)]
        condition=max(opts,key=lambda k:(report[k]["offside"],report[k]["offside"]/report[k]["n"])) if opts else None
    else:
        condition=json.loads((DEST/"train.json").read_text())["condition"]
        if condition:report[condition]=measure(rows,condition)
    passed=condition is not None and good(base,report[condition])
    save(DEST/(stage+".json"),dict(fixtures=len(tasks),condition=condition,broad=base,subsets=report,passed=passed,
         criterion="Among original pass-aim warnings, keep at least 40% of true whistles (at least 3), intervene on at most 65% of passes, increase precision at least 45%, and avoid an increased share of originally completed passes. Require five fixtures. Apply the same condition and criteria on the reserve."))
    print(stage,condition,passed,base,report,flush=True)
if __name__=="__main__":run(sys.argv[1])
