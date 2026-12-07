"""Check whether paired preference training learned a useful ordering below the greedy cutoff."""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import numpy as np
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import save
from play_crowded_warning import read
from rank_passes_at_full_time import WEIGHTS,improves,metrics
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX,policy_id
from train_whistle_pass_preferences import BASE,OUT as ADAPTER,SYSTEM,records

OUT=ADAPTER/"calibrated-token-ranking"
PROMPT=SYSTEM.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX


def scored(group,cp,name,rows):
    dest=OUT/(group+"-"+name+".json")
    if dest.is_file():return read(dest)
    cache=DecisionCache(CACHE,PROMPT,cp);pol=policy_id(cp,PROMPT)
    try:
        with ThreadPoolExecutor(8) as pool:list(pool.map(lambda r:cache.choose(r["text"]),rows))
    finally:cache.db.close()
    result=[]
    with sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True) as db:
        for r in rows:
            v=json.loads(db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pol,r["text"])).fetchone()[0])
            lp=v["mean_logprobs"];margin=lp["h"]-lp["6"]
            assert set(lp)=={"6","h"} and all(len(z)==2 for z in v["ordered_logprobs"].values())
            result.append(dict(seed=r["seed"],tick=r["tick"],margin=margin))
    save(dest,result);return result


def get(group):
    rows=records(group)
    margins={}
    for name,folder in (("base",BASE),("trained",ADAPTER)):
        cp=(folder/"sampler-checkpoint.txt").read_text().strip()
        values=scored(group,cp,name,rows)
        assert [(v["seed"],v["tick"]) for v in values]==[(r["seed"],r["tick"]) for r in rows]
        margins[name]=np.array([r["margin"] for r in values])
    margins["update"]=margins["trained"]-margins["base"]
    return rows,margins


def pair_accuracy(rows,margins):
    rewards=np.array([np.array(r["delta"])@WEIGHTS for r in rows])
    a=margins[rewards>0];b=margins[rewards<0]
    if not len(a) or not len(b):return None
    return float(np.mean((a[:,None]>b)+.5*(a[:,None]==b)))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=PROMPT,method="The preferred Tinker epoch returned the same single greedy button as the starting weights at all 76 independent openings. Query the actual log probability of both legal tokens in both menu orders. Compare base margin, trained margin and change in margin after training. Use the 25th, 50th and 75th percentiles of training scores as candidate offsets, select on the 73 independent tuning openings, then commit the decoder before loading the two held-out groups. A calibrated cutoff can choose carrying even if the uncalibrated pass token leads. Rank by fixture-weighted terminal utility and the same clean-win and concession criteria. Check ability to distinguish actual positive from negative terminal reward independently."))
    train,tr=get("train");tune,tu=get("tune");choices=[]
    for name in ("base","trained","update"):
        for q in (.25,.50,.75):
            cut=float(np.quantile(tr[name],q));m=metrics(tune,tu[name]>cut)
            choices.append((improves(m),m["utility_per_fixture"],name,q,cut,m))
    ok,_,kind,q,cut,s=max(choices,key=lambda v:v[:4])
    frozen_json(OUT/"model.json",dict(score=kind,training_quantile=q,cut=cut,tuning=s,tune_passed=bool(ok)))
    report={}
    for group in ("held","replication"):
        rs,ms=get(group)
        fit=metrics(rs,ms[kind]>cut);greedy=metrics(rs,ms["trained"]>0)
        report[group]=dict(rule=fit,balanced_greedy=greedy,greedy_passes=int((ms["trained"]>0).sum()),
            auroc={name:pair_accuracy(rs,values) for name,values in ms.items()},
            passed=bool(ok and improves(fit)))
        print(group,fit,report[group]["auroc"],report[group]["passed"],flush=True)
    save(OUT/"report.json",report)


if __name__=="__main__":main()
