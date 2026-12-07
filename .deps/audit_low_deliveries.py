"""Measure low inward passes played by opponents into the defensive third."""
from collections import Counter
from math import dist
from diagnose_frozen_difficulty import HARD,MEDIUM,OUT
from match_store import load_match,save
from tactical_context import xy


def delivery(rows,i):
    s=rows[i]["state"]
    b=s["ball"];v=s["ball_direction"]
    if (i<1 or s["mode"]!="normal" or s["possession"][0]!=-1 or b[0]>-.52
        or abs(b[1])*83.6>27 or b[2]>2.6 or abs(v[1])*83.6<.5 or b[1]*v[1]>=0
        or abs(v[1])*83.6<abs(v[0])*54.4*.6):
        return False
    for prev in reversed(rows[max(0,i-25):i]):
        z=prev["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            break
        if z["possession"][0]>=0:
            return z["possession"][0]==1
    return False


if __name__=="__main__":
    result={}
    for level,folder in (("medium",MEDIUM),("hard",HARD)):
        c=Counter()
        for f in folder.glob("match-*.json"):
            g=load_match(f);rs=g["decisions"];last=-100;goals=set()
            for i,r in enumerate(rs):
                if not delivery(rs,i):continue
                c["frames"]+=1
                gap=i-last;last=i
                if gap<30:continue
                c["events"]+=1
                end=next((j for j in range(i+1,min(i+51,len(rs))) if rs[j]["state"]["score"]!=r["state"]["score"]),None)
                if end and rs[end]["state"]["score"][1]>r["state"]["score"][1]:
                    c["followed_by_concession"]+=1
                    goals.add(end)
            c["different_concessions"]+=len(goals)
        result[level]=c
    save(OUT/"low-deliveries.json",result);print(result)
