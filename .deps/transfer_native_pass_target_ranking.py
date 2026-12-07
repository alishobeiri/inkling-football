"""Check whether a frozen receiver distribution finds risky passes missed by a single heading."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from calibrate_native_pass_targets import BUTTON, OUT as CALIBRATION, dist, geometry
from match_store import load_match,save
from offside_attempt import initial_request
from onside_passing import margin
from passing_targets import held_key
from verify_restart_recipient import BASE,OUT,PARENT


def measure(path):
    game=load_match(path);rows=game["decisions"]
    engine=json.loads((OUT/"full-contacts"/path.name).read_text())["touches"]
    results=[];seen=set()
    with np.load(CALIBRATION/"target-estimator.npz") as weights:
        for touch in engine:
            if touch["team"] or touch["type"]!="kicked" or touch["action"] not in BUTTON or "targets" not in touch:
                continue
            end=touch["tick"];n=touch["shirt"];target=touch["targets"][2]
            if end<0 or not n or not 0<=target<11:
                continue
            requests=[]
            for i in range(end,max(-1,end-26),-1):
                r=rows[i];s=r["state"]
                if s["score"]!=rows[end]["state"]["score"] or s["mode"]!="normal" or s["active"]!=n or s["possession"] not in ([0,n],[-1,-1]):
                    break
                if r["reply"] in ("p","h","l","s"):
                    requests.append(i)
            if not requests:
                continue
            i=requests[-1];s=rows[i]["state"];key=rows[i]["reply"]
            if i in seen or key!=BUTTON[touch["action"]] or not initial_request(rows,i) or not held_key(s):
                continue
            x,mask,nominal,_=geometry(rows,i,key)
            if not mask[target]:
                continue
            seen.add(i)
            z=np.clip((x-weights["mean"])/weights["scale"],-7,7)
            p=dist(z[None,:,:],mask[None,:],weights["w"])[0]
            rank=np.argsort(-p,kind="stable")
            margins=np.asarray([margin(s,j) for j in range(11)])
            results.append(dict(seed=game["seed"],tick=i,contact=end,button=key,target=target,
                nominal=int(nominal),rank=[int(v) for v in rank[:2]],at_risk=bool(margins[target]>0),
                nominal_margin=float(margins[nominal]),risk=float(p[margins>0].sum())))
    return results


if __name__=="__main__":
    groups={"source":[p for stage in ("development","confirmation") for p in (BASE/stage/"danger_read").glob("match-*.json")],
            "independent":list((PARENT/"development/usual").glob("match-*.json"))}
    report={}
    for group,paths in groups.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows=[r for batch in pool.map(measure,sorted(paths)) for r in batch]
        budget=max(1,round(.1*len(rows)))
        stats=dict(passes=len(rows),target_beyond_line=sum(r["at_risk"] for r in rows),
                   nominal_correct=sum(r["nominal"]==r["target"] for r in rows),
                   top_one=sum(r["rank"][0]==r["target"] for r in rows),
                   top_two=sum(r["target"] in r["rank"] for r in rows),warnings=budget)
        for key in ("nominal_margin","risk"):
            top=sorted(rows,key=lambda r:r[key],reverse=True)[:budget]
            stats[key+"_flagged_actual_offside_target"]=sum(r["at_risk"] for r in top)
        report[group]=stats
        print(group,stats,flush=True)
    save(OUT/"transfer-pass-target-ranking.json",report)
