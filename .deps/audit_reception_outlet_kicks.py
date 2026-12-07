"""Locate real pass releases, next contacts and shots in the whole-match outlet comparison."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

from compare_hard_chance_creation import classify
from confirm_outlet_each_reception import OUT as REPEAT
from match_store import load_match,save
from play_crowded_warning import read
from play_outlet_each_reception import OUT
from play_reception_pace import OUT as PACE
from qualify_full_time_pass_value import OUT as ARCHIVED
from trace_native_concessions import scan


def inspect(path):
    g=load_match(path);rows=g["decisions"]
    cache=path.parent/"physical-contacts";cache.mkdir(exist_ok=True)
    review=scan((path,cache));assert review["score"]==g["score"]
    seen=review["touches"];ticks=[e["tick"] for e in seen]
    frames=[(s["mode"]!="normal",s["score"],*s["possession"],s["ball"][0]) for s in (r["state"] for r in rows)]
    widths=[83.6*r["state"]["ball"][1] for r in rows]
    shots=[(e["tick"],e["ms"],e["team"],e["shirt"],8,0) for e in seen if e["action"]=="shot" and e["type"]=="kicked"]
    stats=Counter(classify(frames,shots,widths)["totals"])
    for i,row in enumerate(rows):
        tag=row.get("forward_pass_value")
        if not tag or row["reply"]!="h":continue
        stats["coach_selected_high_pass"]+=1
        s=row["state"];n=s["active"];cut=min(i+15,len(rows)-1);kick=None
        for j in range(i+1,cut+1):
            if rows[j]["state"]["score"]!=s["score"] or rows[j]["state"]["mode"]!="normal":
                cut=j-1;break
        start=bisect_left(ticks,i)
        for j in range(start,len(seen)):
            e=seen[j]
            if e["tick"]>cut or e["team"] or e["shirt"]!=n:break
            if e["type"]=="kicked" and e["action"] in ("short pass","long pass","high pass","shot","header"):
                if e["action"]=="high pass":kick=j
                break
        if kick is None:continue
        stats["forward_loft_physically_released"]+=1
        for e in seen[kick+1:]:
            if e["tick"]>min(i+60,len(rows)-1):break
            if e["team"]==0 and e["shirt"]==n:continue
            if any(rows[t]["state"]["mode"]!="normal" or rows[t]["state"]["score"]!=s["score"]
                   for t in range(i+1,e["tick"]+1)):break
            if e["team"]:
                stats["opponent_next"]+=1
            else:
                stats["teammate_next"]+=1
                stats["predicted_receiver_next"]+=e["shirt"]==tag["receiver"]
            break
    return g["seed"],stats


def main(stage):
    if stage=="screen":sources=((ARCHIVED,"screen","current"),(OUT,"screen","value"))
    elif stage=="confirmation":sources=((PACE,"screen","current"),(OUT,"confirmation","value"))
    elif stage=="fresh":sources=((REPEAT,"fresh","current"),(REPEAT,"fresh","value"))
    else:raise ValueError(stage)
    report={};allseeds=None
    with ProcessPoolExecutor(3) as pool:
        for root,name,arm in sources:
            ps=sorted(root.glob(name+"-*/"+arm+"/match-*.json"))
            assert len(ps)==40
            rs=list(pool.map(inspect,ps))
            seeds=sorted(n for n,stats in rs)
            if allseeds is None:allseeds=seeds
            else:assert allseeds==seeds
            report[arm]=sum((c for _,c in rs),Counter())
    save(OUT/(stage+"-kicks.json"),report);print(stage,report,flush=True)


if __name__=="__main__":main(sys.argv[1])
