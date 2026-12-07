"""Freeze a pass-release warning on development matches, then measure precision and opportunity cost on new seeds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from fit_receiver_offside_risk import OUT as HIST
from kick_release_aim import snapshot
from match_store import load_match,save
from probe_contested_outlet import BASE
OUT=HIST/"kick-angle"
RULES=("all","already_beyond","safe_original_heading","changing_aim","ground")

def cases(pair):
    path,ref=map(Path,pair)
    g=load_match(path);rs=g["decisions"]
    calls={e["decision"] for e in json.loads(ref.read_text())["offsides"] if e["awarded_to"]==1}
    records=[]
    for i in range(1,len(rs)-50):
        r=rs[i];f=snapshot(rs,i,r["reply"])
        if not f:continue
        s=r["state"];tag="pending"
        for j in range(i+1,i+50):
            z=rs[j]["state"];side,n=z["possession"]
            if j-1 in calls:tag="offside";break
            if z["score"]!=s["score"] or z["mode"]!="normal":tag="stoppage";break
            if side==1:tag="theirs";break
            if side==0 and n!=s["active"]:tag="completed";break
            if j>i+1 and rs[j].get("reply") in ("p","s","l","h"):
                from offside_attempt import initial_request
                if initial_request(rs,j):break
        records.append(dict(seed=g["seed"],path=str(path),tick=i,level=path.parents[1].name,outcome=tag,**f))
    return records
def fits(r,k):
    return {"all":True,"already_beyond":r["now"]>=.45,"safe_original_heading":not r["turn_from_risky"],
        "changing_aim":r["changed"],"ground":r["key"]=="p"}[k]
def counts(rs):
    a=Counter(r["outcome"] for r in rs)
    return dict(alerts=len(rs),offsides=a["offside"],completions=a["completed"],opponent=a["theirs"],precision=round(a["offside"]/max(1,len(rs)),4))
def run():
    OUT.mkdir(exist_ok=True);paths=json.loads((HIST/"sample.json").read_text())["groups"]
    from audit_final_receptions import OUT as DEF
    fresh=DEF/"full-second"/"confirmation"
    design=json.loads((fresh.parent/"design.json").read_text())
    paths["fresh"]=[[str(fresh/l/"usual"/f"match-{seed}.json"),str(fresh/"referee"/f"{l}-usual-match-{seed}.json")] for l,ss in design["seeds"]["confirmation"].items() for seed in ss]
    old_seeds={Path(p).stem for k in ("train","tune","test") for p,_ in paths[k]}
    assert all(Path(p).stem not in old_seeds for p,_ in paths["fresh"])
    detail=dict(method="At the first release of a held pass, estimate destinations from the actual button duration and proposed heading. Contrast the chosen heading with an open and onside alternate. Choose one condition using only training matches. Require at least 12 true calls and 18% precision during selection. Require at least four true calls and 15% precision on tuning, then the same with 20% precision on fresh frozen-incumbent matches before gameplay.")
    save(OUT/"release-design.json",detail)
    selected=None;results={}
    for split in ("train","tune","fresh"):
        file=OUT/(split+"-release-cases.json")
        if not file.exists():
            if not all(Path(q).exists() for _,q in paths[split]):
                print("waiting on independent native referee reports",split,flush=True);return
            with ProcessPoolExecutor(max_workers=2) as pool:rows=[r for g in pool.map(cases,paths[split]) for r in g]
            save(file,rows)
        else:rows=json.loads(file.read_text())
        if split=="train":
            choices={k:counts([r for r in rows if fits(r,k)]) for k in RULES}
            possible=[k for k,v in choices.items() if v["offsides"]>=12 and v["precision"]>=.18]
            selected=max(possible,key=lambda k:(choices[k]["offsides"],choices[k]["precision"])) if possible else None
            results[split]=choices
            if selected is None:break
        else:
            result=counts([r for r in rows if fits(r,selected)])
            results[split]=result
            if result["offsides"]<4 or result["precision"]<(.2 if split=="fresh" else .15):break
    f=results.get("fresh",{});passed=f.get("offsides",0)>=4 and f.get("precision",0)>=.2
    save(OUT/"release-validation.json",dict(rule=selected,passed=passed,results=results));print(selected,passed,results,flush=True)
if __name__=="__main__":run()
