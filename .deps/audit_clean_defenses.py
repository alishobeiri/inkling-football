"""Use the native referee and state trajectory to score each frozen policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import median
import json
import sys
import time
from actual_pass_results import sample
from audit_referee_offsides import inspect
from compare_clean_defenses import NAMES, OUT, PRIOR, SEEDS
from handoff_press_read import opening
from match_store import load_match, save
from measure_offside_possession import fixture, metrics
from switch_followup import transferred
from verify_pass_review_matches import check

def first_regain(rows,i):
    start=rows[i]["state"]
    for j in range(i+1,min(i+51,len(rows))):
        s=rows[j]["state"]
        if start["score"]!=s["score"] or s["mode"]!="normal":
            break
        if s["possession"][0]==0:
            return j-i
    return None

def audit(args):
    stage,mode,seed=args
    root=OUT/stage
    path=root/"medium"/mode/f"match-{seed}.json"
    ref=root/"referee"/f"medium-{mode}-{path.name}"
    original=PRIOR/"referee"/ref.name
    if stage=="development" and mode=="usual":
        assert original.exists()
        if not ref.exists():
            ref.symlink_to(original)
    elif not ref.exists():
        save(ref,inspect(path))
    _,_,c=sample((root,"medium",mode,seed))
    _,_,_,spells=fixture((root,"medium",mode,seed))
    g=load_match(path)
    rows=g["decisions"]
    switches=[]
    handoffs=Counter()
    for i,row in enumerate(rows):
        if transferred(rows,i):
            switches.append(dict(tick=i,shirt=row["state"]["active"],previous_shirt=rows[i-1]["state"]["active"],
                                 first=row["reply"],regain=first_regain(rows,i)))
        if mode!="read":continue
        f=opening(rows,i)
        if f:
            handoffs["offered"]+=1
            handoffs["manual" if f["manual"] else "automatic"]+=1
            handoffs["chose_press" if row["reply"]=="c" else "chose_cover"]+=1
            assert row["reply"] in ("c",f["back"])
            if row["reply"]=="c" and i+1<len(rows) and "pressure" in rows[i+1]["state"]["sticky"]:
                assert rows[i+1]["reply"]=="C"
                handoffs["press_held_then_released"]+=1
    return dict(mode=mode,seed=seed,passes=c,spells=spells,handoffs=handoffs,switches=switches)

def run(stage):
    root=OUT/stage
    modes=NAMES if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    (root/"referee").mkdir(parents=True,exist_ok=True)
    tasks=[(stage,m,s) for s in SEEDS[stage] for m in modes]
    records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=list(tasks)
        running={}
        while pending or running:
            for item in list(pending):
                _,m,s=item
                if len(running)>=4:break
                if (root/"medium"/m/f"match-{s}.json").exists():
                    pending.remove(item)
                    running[pool.submit(audit,item)]=item
            for job in list(running):
                if job.done():
                    records.append(job.result())
                    del running[job]
            if pending or running:time.sleep(1)
    summary={}
    for m in modes:
        rs=[r for r in records if r["mode"]==m]
        pc=sum((Counter(r["passes"]) for r in rs),Counter())
        spells=sum((Counter(r["spells"]) for r in rs),Counter())
        h=sum((Counter(r["handoffs"]) for r in rs),Counter())
        sw=[x for r in rs for x in r["switches"]]
        successful=[s["regain"] for s in sw if s["regain"] is not None]
        summary[m]=dict(matches=len(rs),offsides=pc["all_offsides"],passes=int(pc["pass_requests"]),
            completions=int(pc["reached_teammate"]),completion_pct=round(100*pc["reached_teammate"]/pc["pass_requests"],2),
            possession={k:round(v,3) for k,v in metrics(spells).items()},handoffs=h,
            manual_switches=len(sw),manual_first_press=sum(s["first"]=="c" for s in sw),
            manual_regained_5s=len(successful),median_seconds_if_regained=median(successful)/10 if successful else None)
    save(root/"referee-possession-switches.json",dict(summary=summary,records=records))
    print(summary,flush=True)

def verify(stage,modes):
    with ProcessPoolExecutor(max_workers=2) as pool:
        for mode in modes:
            paths=[OUT/stage/"medium"/mode/f"match-{s}.json" for s in SEEDS[stage]]
            records=list(pool.map(check,paths))
            save(OUT/stage/(mode+"-native-verification.json"),records)
            print(mode,sum(r["verified_decisions"] for r in records),flush=True)

if __name__=="__main__":
    if len(sys.argv)==2:run(sys.argv[1])
    else:verify(sys.argv[1],sys.argv[2:])
