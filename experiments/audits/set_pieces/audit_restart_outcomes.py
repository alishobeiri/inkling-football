"""Count the immediate and subsequent outcomes of long opposing free kicks from the match record."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
from compare_restart_reception import OUT
from match_store import load_match,save
from restart_flight import launch

def inspect(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    c=Counter(matches=1);events=[]
    previous=None
    for i in range(len(rows)-1):
        start=launch(rows,i)
        if start is None or start==previous:continue
        previous=start
        before=rows[i]["state"];first=None;box=False;ga=False
        for j in range(i+1,len(rows)):
            z=rows[j]["state"]
            if z["score"]!=before["score"]:
                ga=z["score"][1]>before["score"][1]
                break
            if z["mode"]!="normal":break
            side,n=z["possession"]
            if side>=0 and first is None:first=[side,n]
            if side==0:break
            box|=side==1 and z["ball"][0]*54.4<=-37.9 and abs(z["ball"][1])*83.6<=20.16
        c.update(long_free_kicks=1,our_first_touch=bool(first and first[0]==0),
                 their_first_touch=bool(first and first[0]==1),unresolved=first is None,
                 their_box_entry_before_regain=box,conceded_before_regain=ga)
        events.append(dict(restart=start,first=first,entered=box,conceded=ga))
    return path.parents[1].name,path.parent.name,dict(seed=g["seed"],counts=c,events=events)

if __name__=="__main__":
    stage=OUT/"paired"/sys.argv[1]
    totals={};records={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for level,mode,record in pool.map(inspect,sorted(stage.glob("*/*/match-*.json"))):
            totals.setdefault(level,{}).setdefault(mode,Counter()).update(record["counts"])
            records.setdefault(level,{}).setdefault(mode,[]).append(record)
    save(stage/"restart-outcomes.json",dict(totals=totals,records=records))
    for level,ms in totals.items():
        for mode,c in ms.items():print(level,mode,dict(c),flush=True)
