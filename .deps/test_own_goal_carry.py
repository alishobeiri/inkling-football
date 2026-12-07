"""Repeat an observed backward carry and all comparable possessions, with Inkling choosing the turn."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from own_goal_carry import SYSTEM,first_text,opportunity
from probe_moving_short_target import engine
from trace_native_concessions import OFFICIAL,OUT as PARENT,source

OUT=PARENT/"turn-out-before-own-goal"

def files(stage):
    if stage=="focal":return [OFFICIAL/"match-1146300936.json"]
    if stage in ("archive_a","archive_b"):
        from probe_moving_short_target import paths
        return paths(stage)
    return sorted(source(stage).glob("match-*.json"))

def starts(arg):
    p,stage=arg;g=load_match(p);rows=g["decisions"];events=[];last=-50
    for i,r in enumerate(rows):
        f=opportunity(r["state"],r["reply"])
        if not f:continue
        if i-last>=24 and i+130<len(rows):
            events.append(dict(seed=g["seed"],tick=i,key=r["reply"],**f))
        last=i
    if stage=="focal":
        events=[e for e in events if 1309<=e["tick"]<1379]
        assert len(events)==1,events
    return events

def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="One official goal last touched by our own outfielder followed a controlled run back toward our goal. Before the final recovery, give Inkling the option to turn toward the near touchline while it still owns the ball and has room there. For up to five more ticks repeat the choice only while the same player still controls the same retreating run. At each step Inkling can choose its previous action. Check the focal replay, then every matching situation from two separate sets of 20 medium games, selected without using their outcomes. Require less conceded on the pooled ordinary runs, no increase in either set, no fewer goals for pooled, and a real changed action in each set before full-match evaluation."))
    dest=OUT/(stage+"-positions.json")
    if not dest.is_file():
        with ProcessPoolExecutor(max_workers=2) as pool:
            es=[e for v in pool.map(starts,[(p,stage) for p in files(stage)]) for e in v]
        save(dest,es)
    return json.loads(dest.read_text())

def opening(rows,i,k,f,ask):
    d=opportunity(rows[i]["state"],k)
    assert d and f["key"]==k and all(d[key]==f[key] for key in d)
    return ask(SYSTEM,first_text(d,k))

def follow(rows,start,i,k,f,ask):
    orig=rows[start]["state"];wide=f["wide"]
    if (i-start>5 or rows[start]["reply"]!=wide or
        any(r["state"]["possession"]!=orig["possession"] or r["state"]["active"]!=orig["active"]
            or r["state"]["score"]!=orig["score"] or r["state"]["mode"]!="normal" for r in rows[start+1:i+1])):return k
    d=opportunity(rows[i]["state"],k)
    if not d or d["wide"]!=wide:return k
    return ask(SYSTEM,f"The same defender still has the ball and is moving toward our goal. {wide}=finish turning toward the near touchline | {k}=resume running back")

def main(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    es=plan(stage);ids={e["seed"] for e in es};ps=[p for p in files(stage) if int(p.stem[6:]) in ids]
    cp=(OFFICIAL/"sampler-checkpoint.txt").read_text().strip()
    assert all((p.parent/"sampler-checkpoint.txt").read_text().strip()==cp for p in ps)
    db=DecisionCache(CACHE,"",cp)
    try:rs=collect(ps,stage,db,OUT,__file__) if ps else []
    finally:db.db.close()
    assert len(rs)==len(es)
    counts={}
    for m in ("usual","turn"):
        c=Counter()
        for r in rs:
            a=r["outcomes"][m];c["changed"]+=a["buttons"][0]!=r["event"]["key"];c[a["first"][0]]+=1
            for key in ("gf","ga","owned_ticks"):c[key]+=a[key]
        counts[m]=c
    save(OUT/(stage+".json"),dict(n=len(rs),counts=counts,events=rs));print(stage,len(rs),counts,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3],opening=opening,follow=follow,output=OUT,variant="turn")
    elif sys.argv[1]=="scan":
        for a in sys.argv[2:] or ("focal","development","confirmation"):print(a,len(plan(a)),flush=True)
    else:main(sys.argv[1])
