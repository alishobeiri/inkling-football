"""Count the consequences of lead-protecting passes scored just below the current offside cutoff."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import log
import json
from compare_leading_offsides import OUT as PARENT
from match_store import load_match,save
from offside_attempt import facts,initial_request,log_odds
from protect_lead_pass import protecting
OUT=PARENT/"offside-equalizer"
def sample(args):
    stage,p=args
    root=PARENT/stage;g=load_match(p);rs=g["decisions"]+[dict(state=g["final_state"])]
    calls={e["decision"] for e in json.loads((root/"referee"/("medium-score-"+p.name)).read_text())["offsides"] if e["awarded_to"]==1}
    events=[]
    for i,row in enumerate(rs[:-1]):
        s=row["state"]
        if row["reply"]!="p" or row.get("proposed_reply")!="p" or not protecting(s) or not initial_request(rs,i):continue
        v=log_odds(facts(rs,i,"p"),g["features"]["pass_review"]["model"])
        if not log(.09/.91)<=v<g["features"]["protect_lead_pass"]["short_cut"]:continue
        outcome="unresolved"
        for j in range(i+1,min(len(rs),i+56)):
            z=rs[j]["state"];side,n=z["possession"]
            if j-1 in calls:outcome="offside";break
            if z["mode"]!="normal" or z["score"]!=s["score"]:outcome="stoppage";break
            if side==1:outcome="opponent control";break
            if side==0 and n!=s["active"]:outcome="completed";break
            if rs[j].get("reply") in ("p","h","l","s") and initial_request(rs,j):break
        events.append(dict(seed=g["seed"],tick=i,outcome=outcome))
    return events
def main():
    report={}
    for stage in ("development","confirmation"):
        paths=sorted((PARENT/stage/"medium/score").glob("match-*.json"))
        with ProcessPoolExecutor(max_workers=2) as pool:events=[r for grp in pool.map(sample,[(stage,p) for p in paths]) for r in grp]
        report[stage]=dict(matches=len(paths),counts=Counter(r["outcome"] for r in events),cases=events)
    save(OUT/"independent-borderline-passes.json",dict(description="Every unaltered lead-protecting short pass with estimated offside probability between 9% and the deployed 10% cutoff in the 40 paired development and confirmation fixtures. Excludes the qualification that supplied the equalizer.",groups=report));print({k:v["counts"] for k,v in report.items()})
if __name__=="__main__":main()
