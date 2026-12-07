"""Compare the first different receiver input in each pair while both matches still have identical states."""
from collections import Counter
from pathlib import Path
import sys

from fit_own_pass_race import OUT
from match_store import load_match,save
from pass_reception_race import briefing


def end(game,i):
    rows=game["decisions"]+[dict(state=game["final_state"])]
    first=rows[i]["state"]
    owner="unresolved"
    dt=None
    for j in range(i+1,min(i+51,len(rows))):
        state=rows[j]["state"]
        if state["score"]!=first["score"] or state["mode"]!="normal":
            owner="stoppage"
            break
        if state["possession"][0]!=-1:
            owner="ours" if state["possession"][0]==0 else "theirs"
            dt=j-i
            break
    z=rows[min(i+150,len(rows)-1)]["state"]
    return dict(side=owner,ticks=dt,gf=z["score"][0]-first["score"][0],ga=z["score"][1]-first["score"][1])


def compare(original,candidate):
    counts=Counter()
    cases=[]
    for path in sorted(candidate.glob("match-*.json")):
        if not (original/path.name).exists():
            continue
        a,b=load_match(original/path.name),load_match(path)
        counts["matches"]+=1
        for i,(r,v) in enumerate(zip(a["decisions"],b["decisions"])):
            assert r["state"]==v["state"]
            if r["reply"]==v["reply"]:
                continue
            cue=briefing(b,i)
            assert cue is not None
            left,right=end(a,i),end(b,i)
            counts.update(changed_matches=1,regular_ours=left["side"]=="ours",candidate_ours=right["side"]=="ours",
                          regular_gf=left["gf"],regular_ga=left["ga"],candidate_gf=right["gf"],candidate_ga=right["ga"])
            cases.append(dict(seed=a["seed"],tick=i,regular_key=r["reply"],candidate_key=v["reply"],cue=cue[0],
                              reference=left,candidate=right))
            break
        else:
            assert a["final_state"]==b["final_state"]
    return dict(counts=counts,events=cases)


if __name__=="__main__":
    reference,candidate,destination=map(Path,sys.argv[1:])
    result=compare(reference,candidate)
    save(destination,result)
    print(result["counts"])
