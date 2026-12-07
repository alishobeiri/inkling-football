"""Measure where Inkling presses and how shape-first defending affects full results."""
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist

from test_closest_presser import ROOT, SOURCE, SCREEN, SEEDS, CACHE, SCENARIO, quality
from closest_presser import geometry, METRES
from danger_press import GUIDE, briefing, cover_route, danger
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt
from tactical_context import xy

OUT=SCREEN/"danger-only"
CONFIRM=list(range(7681,7701))


def configuration(contain=False,band=False,receiver=False):
    cfg=json.loads((SOURCE/"features.json").read_text())
    system=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES
    hints=dict(system=system)
    if contain:hints["contain"]=True
    if band:hints["band"]=True
    if receiver:hints["receiver"]=json.loads((SOURCE.parent.parent/"opponent-pass-forecast/model.json").read_text())
    return dict(cfg,defensive_switch={},danger_press=hints)


def audit(g):
    counts=Counter();rows=g["decisions"]
    for i,r in enumerate(rows):
        s=r["state"];f=geometry(s)
        if f is None:continue
        zone=danger(s,f["carrier"]) or "shape";counts[zone+"_ticks"]+=1
        k=r["reply"];active=s["active"]
        counts[zone+"_switches"]+=int(k=="w")
        counts[zone+"_two_within_4m"]+=int(sum(v<4 for v in f["gap"].values())>=2)
        if "danger_press" in g["features"]:
            if "receiver" in g["features"]["danger_press"]:
                from screen_entry import briefing as screen_briefing
                _,opts,_=screen_briefing(g,i)
                counts["chose_to_screen_entry"]+=int(opts.get(k)=="block the passing lane into danger")
            elif g["features"]["danger_press"].get("band"):
                from cover_band import briefing as band_briefing
                _,opts,_=band_briefing(g,i)
            elif g["features"]["danger_press"].get("contain"):
                from contain_carrier import briefing as contain_briefing
                _,opts,_=contain_briefing(g,i)
            else:
                _,opts,_=briefing(g,i)
            counts[zone+"_unlisted_button"]+=int(k not in opts)
            counts[zone+"_chose_press"]+=int(opts.get(k,"").startswith(("press their","contest their")))
        if i+1>=len(rows):continue
        nxt=rows[i+1]["state"]
        if nxt["mode"]!="normal" or nxt["score"]!=s["score"]:continue
        if zone=="shape":
            _,_,gap,_,target=cover_route(s,f)
            cur=xy(s["ours"][active]);after=xy(nxt["ours"][active])
            gain=(dist(cur,f["carrier"])-dist(after,f["carrier"]))*METRES
            loss=dist(after,target)*METRES-gap
            counts["safe_ticks_advancing_on_carrier_away_from_cover"]+=int(gain>.15 and loss>.15)
            counts["safe_measured_ticks"]+=1
    return counts


def evaluate(stage,mode,seeds):
    if stage=="development" and mode=="usual":
        folder=SCREEN/"development/usual"
    else:
        folder=OUT/stage/mode;folder.mkdir(exist_ok=True,parents=True)
        cfg=configuration(mode=="contain",mode in ("band","screen"),mode=="screen") if mode!="usual" else json.loads((SOURCE/"features.json").read_text())
        save(folder/"features.json",cfg)
        for f in ("tactics.txt","sampler-checkpoint.txt"):shutil.copyfile(SOURCE/f,folder/f)
        subprocess.run([str(ROOT/".training/bin/python"),"-u","evaluate_inkling.py",str(folder),"--view","12",
            "--interval","1","--difficulty","medium","--cache",str(CACHE),"--checkpoint",str(SOURCE/"sampler-checkpoint.txt"),
            "--seeds",*map(str,seeds)],cwd=ROOT,check=True)
    scores=[];metrics=Counter()
    for seed in seeds:
        g=load_match(folder/f"match-{seed}.json")
        assert g["seed"]==seed and g["finished"] and g["frames"]==len(g["decisions"])==3001
        scores.append(g["score"]);metrics.update(audit(g))
    return dict(**score_totals(scores),scores=scores,defense=dict(metrics))


def warm_band():
    from cover_band import decision
    from evaluate_inkling import DecisionCache
    cfg=configuration(band=True);freq=Counter();system=cfg["danger_press"]["system"]
    for seed in SEEDS[::4]:
        g=load_match(SCREEN/"development/usual"/f"match-{seed}.json")
        g["features"]=cfg
        for i in range(len(g["decisions"])):
            _,msg=decision(g,i)
            if msg and msg[0]["content"]==system:freq[msg[-1]["content"]]+=1
    cache=DecisionCache(CACHE,system,(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(cache.choose,[text for text,_ in freq.most_common(420)]))
    finally:
        cache.db.close()


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==["--warm-band"]:
        warm_band()
        sys.exit()
    mode=sys.argv[1][2:] if sys.argv[1:] in (["--contain"],["--band"],["--screen"]) else "danger-only"
    validation={"danger-only":CONFIRM,"contain":list(range(7701,7721)),"band":list(range(7721,7741)),
                "screen":list(range(7741,7761))}[mode]
    save(OUT/("design.json" if mode=="danger-only" else f"{mode}-design.json"),dict(development=SEEDS,confirmation=validation,mode=mode,
         danger="Penalty area, central shooting lane within 24 m of the goal line and 13 m laterally, or a wide carrier within 13 m of the goal line with a central target. Other opponent possessions use role-specific covering positions.",
         measures="Count actual chosen switches and press directions by zone, unlisted keys, and the active shirt moving at least 15 cm both toward the carrier and away from cover on a safe tick. Score full medium games against identical fixtures."))
    for stage,seeds in (("development",SEEDS),("confirmation" if mode=="danger-only" else f"{mode}-confirmation",validation)):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={m:pool.submit(evaluate,stage,m,seeds) for m in ("usual",mode)}
            result={m:f.result() for m,f in futures.items()}
        save(OUT/(f"{stage}.json" if mode=="danger-only" else f"{stage}-{mode}.json"),result)
        print(stage,{m:(r["wins"],r["clean_wins"],r["goals_for"],r["goals_against"]) for m,r in result.items()},flush=True)
        if quality(result[mode])<=quality(result["usual"]) or result[mode]["wins"]<result["usual"]["wins"]-1:
            break
