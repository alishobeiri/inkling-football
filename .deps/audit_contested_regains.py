"""Locate outfield regains under pressure and follow the next turnover through to its outcome."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_possession_threats import sources, SOURCE
from audit_attack_origins import origins
from match_store import load_match, save
from tactical_context import xy

OUT=SOURCE.parents[2]/"contested-regain"


def regains(game):
    rows=game["decisions"]
    phases,_=origins(game)
    phases={p["tick"]:p for p in phases}
    records=[]
    previous=None
    for t,row in enumerate(rows):
        s=row["state"]
        side,owner=s["possession"]
        if s["mode"]!="normal" or t and s["score"]!=rows[t-1]["state"]["score"]:
            previous=None
        if s["mode"]!="normal" or side<0:
            continue
        prior=previous
        previous=(t,side,owner)
        if (side!=0 or not owner or prior is None or prior[1]!=1 or s["ball"][0]>.10
                or s["active"]!=owner):
            continue
        me=xy(s["ours"][owner])
        near=min(dist(me,xy(p))*54.4 for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i])
        vx,vy=xy(s["ours_direction"][owner])
        c=dict(seed=game["seed"],tick=t,controlled=owner,prior_owner=prior[2],loose_ticks=t-prior[0]-1,
               x=round(s["ball"][0]*54.4,2),width=round(abs(s["ball"][1])*83.6,2),nearest=round(near,2),
               vx=round(vx*54.4,3),speed=round((vx*vx+vy*vy)**.5*54.4,3),sprint="sprint" in s["sticky"],
               first=row["reply"],loss=None,retained=False,goals_against=0)
        for j in range(t+1,min(t+31,len(rows))):
            new=rows[j]["state"]
            if new["mode"]!="normal" or new["score"]!=s["score"]:
                break
            team,other=new["possession"]
            if team==0 and other!=owner:
                c["retained"]=True
                break
            if team==1:
                assert j in phases
                c["loss"]=j-t
                c["goals_against"]=phases[j]["goals"]
                break
        records.append(c)
    return records


def sample(p):
    return regains(load_match(p))


def main():
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases=[c for group in pool.map(sample,sources()) for c in group]
    stats={}
    for n,allow in (("all",lambda c:True),("within_4m",lambda c:c["nearest"]<4),
                    ("within_4m_sprint",lambda c:c["nearest"]<4 and c["sprint"]),
                    ("within_4m_backwards",lambda c:c["nearest"]<4 and c["vx"]<-.08),
                    ("beyond_4m",lambda c:c["nearest"]>=4)):
        subset=[c for c in cases if allow(c)]
        stats[n]=dict(regains=len(subset),lost_1s=sum(c["loss"] is not None and c["loss"]<=10 for c in subset),
                      lost_3s=sum(c["loss"] is not None for c in subset),goals=sum(c["goals_against"] for c in subset),
                      first_buttons=Counter(c["first"] for c in subset))
    save(OUT/"audit.json",dict(matches=len(sources()),groups=stats,cases=cases))
    print({k:{a:b for a,b in v.items() if a!="first_buttons"} for k,v in stats.items()},flush=True)


if __name__=="__main__":
    main()
