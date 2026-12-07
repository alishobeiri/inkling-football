"""Test whether an entire forward passing angle is offside before offering a square pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from compare_clean_defenses import PRIOR
from fit_receiver_offside_risk import OUT as BASE
from match_store import load_match,save
from offside_attempt import initial_request
from onside_passing import POWER
from pass_support_angle import across_line,square_support

OUT=BASE/"square-support-angle"
def sample(item):
    path,ref=map(Path,item)
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    calls={e["decision"] for e in json.loads(ref.read_text())["offsides"] if e["awarded_to"]==1}
    result=[]
    for i,r in enumerate(rows[:-1]):
        k=r["reply"]
        if k not in POWER or r.get("proposed_reply",k)!=k:continue
        found=across_line(rows,i,k)
        if not found or not any(v[0]>=0 for v in found.values()):continue
        support=square_support(rows,i)
        if support is None:continue
        outcome="loose"
        for j in range(i+1,min(i+56,len(rows))):
            z=rows[j]["state"]
            if j-1 in calls:outcome="offside";break
            if z["mode"]!="normal" or z["score"]!=r["state"]["score"]:outcome="stoppage";break
            if z["possession"][0]==1:outcome="intercepted";break
            if z["possession"][0]==0 and z["possession"][1]!=r["state"]["active"]:outcome="completed";break
            if rows[j].get("reply") in (*POWER,"s") and initial_request(rows,j):break
        result.append(dict(seed=g["seed"],level=path.parents[1].name,tick=i,button=k,z={w:round(v[0],3) for w,v in found.items()},
                           support=support,outcome=outcome))
    return result

def summarize(records,w,cut):
    past=[r for r in records if r["z"].get(str(w),-100)>=cut]
    c=Counter(r["outcome"] for r in past)
    return dict(passes=len(past),offsides=c["offside"],completed=c["completed"],precision=round(c["offside"]/max(1,len(past)),3))

def main():
    OUT.mkdir(exist_ok=True)
    splits=json.loads((BASE/"sample.json").read_text())["groups"]
    splits["independent"]=[(str(p),str(PRIOR/"referee"/(l+"-usual-"+p.name))) for l in ("medium","hard") for p in sorted((PRIOR/l/"usual").glob("match-*.json"))]
    design=dict(rule="Review the chosen forward pass before pressing the button if every active outfielder in the passing angle is at risk of offside at the kick and there is an unmarked safe square or backward ground outlet. Choose width and minimum projected offside margin on training matches alone, maximize true whistles then precision. Require 12 confirmed calls at 18% precision in training, 3 and 15% on tuning, 5 and 15% on held out and independent cohorts. These thresholds screen warning precision; gameplay still needs to improve on matched complete games.")
    dest=OUT/"design.json"
    if dest.exists():assert design==json.loads(dest.read_text())
    else:save(dest,design)
    results={}
    selected=None
    for split,paths in splits.items():
        local=OUT/(split+".json")
        if not local.exists():
            with ProcessPoolExecutor(max_workers=2) as pool:
                rows=[r for batch in pool.map(sample,paths) for r in batch]
            save(local,rows)
        rows=json.loads(local.read_text())
        if split=="train":
            candidates=[]
            for w in (24,36,48):
                for cut in (0,.75,1.5):
                    v=summarize(rows,w,cut)
                    if v["offsides"]>=12 and v["precision"]>=.18:candidates.append((v["offsides"],v["precision"],w,cut))
            if not candidates:
                print("no qualifying warning on training",flush=True)
                results["train"]={str((w,cut)):summarize(rows,w,cut) for w in (24,36,48) for cut in (0,.75,1.5)}
                break
            _,_,w,cut=max(candidates);selected=(w,cut)
        v=results[split]=summarize(rows,*selected)
        print(split,selected,v,flush=True)
    passed=selected is not None and all(results[k]["offsides"]>=want and results[k]["precision"]>=.15 for k,want in (("tune",3),("test",5),("independent",5)))
    save(OUT/"validation.json",dict(selected=selected,passed=passed,results=results))
if __name__=="__main__":main()
