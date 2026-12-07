"""Track the receiver beyond the first touch and count immediate counterattacks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from fit_pass_counter_risk import OUT as PROJECT,fixtures
from match_store import load_match,save
from pass_counter_risk import POWER,ready

OUT=PROJECT/"receiver-pressure"


def outcome(rows,i):
    s=rows[i]["state"]
    first=opposing=None
    receiver=None
    next_kick=False
    for j in range(i+1,min(len(rows),i+41)):
        z=rows[j]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal":
            return ("direct goal",True,False) if z["score"][1]>s["score"][1] else ("stopped",False,False)
        side,n=z["possession"]
        if side==1:
            opposing=j
            break
        if side==0 and n!=s["active"]:
            first,receiver=j,n
            break
    if first is None and opposing is None:
        return "unresolved",False,False
    if first is not None:
        for j in range(first+1,min(len(rows),first+11)):
            r=rows[j-1]
            if r["state"]["possession"]==[0,receiver] and r["state"]["active"]==receiver and r.get("reply") in ("p","h","l","s"):
                next_kick=True
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":
                return "restart after receipt",z["score"][1]>s["score"][1],z["score"][0]>s["score"][0]
            if z["possession"][0]==1:
                opposing=j
                break
            if z["possession"][0]==0 and z["possession"][1]!=receiver:
                break
        if opposing is None:
            return "kept after receipt",False,False
    kind="direct loss" if first is None else "lost after receiver input" if next_kick else "lost on receiver's first touch"
    entered=False
    for j in range(opposing,min(len(rows),opposing+101)):
        z=rows[j]["state"]
        if z["score"]!=s["score"]:
            return kind,entered or z["score"][1]>s["score"][1],False
        if z["mode"]!="normal" or z["possession"][0]==0:
            break
        if z["possession"][0]==1:
            entered|=z["ball"][0]*54.4<=-37.9 and abs(z["ball"][1])*83.6<=20.16
    return kind,entered,False


def inspect(p):
    g=load_match(p)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    totals=Counter()
    for i,row in enumerate(rows[:-150]):
        if row["reply"] not in POWER or not ready(rows,i):
            continue
        kind,danger,_=outcome(rows,i)
        totals[kind]+=1
        totals[kind+" then dangerous counter"]+=danger
    return totals


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    paths=fixtures()
    with ProcessPoolExecutor(max_workers=4) as pool:
        totals=sum(pool.map(inspect,paths),Counter())
    save(OUT/"first-touch-audit.json",dict(matches=len(paths),counts=totals))
    print(totals,flush=True)
