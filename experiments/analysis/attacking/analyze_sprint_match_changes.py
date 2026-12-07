"""Use the first paired change in each full match to measure subsequent possession and goals."""
from collections import Counter
import json
import sys
from match_store import load_match,save
from probe_contested_sprint import OUT

def trajectory(g,t):
    states=[r["state"] for r in g["decisions"]]+[g["final_state"]];start=states[t]
    s=states[min(t+300,len(states)-1)]
    first=states[t+1:min(t+21,len(states))]
    return dict(score=g["score"],goals_30s=[x-y for x,y in zip(s["score"],start["score"])],
                opponent_controls_2s=any(v["possession"][0]==1 for v in first),
                controlled_ticks_2s=sum(v["possession"][0]==0 for v in first),
                holding_sprint_next="sprint" in states[t+1]["sticky"])

def analyze(stage):
    folder=OUT/"full-matches"/stage
    cases=[];changes=Counter()
    for p in sorted((folder/"control").glob("match-*.json")):
        a=load_match(folder/"usual"/p.name);b=load_match(p)
        for i,(x,y) in enumerate(zip(a["decisions"],b["decisions"],strict=True)):
            assert x["state"]==y["state"]
            if x["reply"]==y["reply"]:continue
            assert y["reply"]=="R" and y["sprint_touch"]["original"]==x["reply"]
            u=trajectory(a,i);s=trajectory(b,i)
            assert u["holding_sprint_next"] and not s["holding_sprint_next"]
            old=u["score"];new=s["score"]
            changes.update(fixtures=1,won_clean_before=old[0]>0 and old[1]==0,won_clean_after=new[0]>0 and new[1]==0,
                opponent_control_before=u["opponent_controls_2s"],opponent_control_after=s["opponent_controls_2s"],
                scored_30s_before=u["goals_30s"][0],scored_30s_after=s["goals_30s"][0],conceded_30s_before=u["goals_30s"][1],conceded_30s_after=s["goals_30s"][1])
            cases.append(dict(seed=b["seed"],tick=i,usual=u,release=s));break
    assert len(list((folder/"control").glob("match-*.json")))==20
    save(folder/"first-release-effects.json",dict(counts=changes,cases=cases));print(stage,changes)
if __name__=="__main__":analyze(sys.argv[1])
