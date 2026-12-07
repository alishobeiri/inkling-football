"""Estimate which observed shot positions benefit from extra hold time, split by match seed."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from fit_duel_cues import SHOT_FIELDS

FAMILY=ROOT/"runs/reliability/pressure-replays"


def score(games,duration,rule=None):
    total=hits=taps=better=worse=changed_flight=0
    effects=[]
    for game in games:
        delta=0
        for case in game["cases"]:
            if rule and (case["features"][rule["field"]]<=rule["threshold"])!=rule["below"]:
                continue
            a,b=case["shots"][str(duration)],case["shots"]["1"]
            total+=1
            hits+=a["scored"]
            taps+=b["scored"]
            delta+=a["scored"]-b["scored"]-a["conceded"]+b["conceded"]
            changed_flight+=a["peak_speed"]!=b["peak_speed"]
        effects.append(delta/max(1,len(game["cases"])))
        better+=delta>0
        worse+=delta<0
    return dict(positions=total,goals=hits,tap_goals=taps,seeds_better=better,seeds_worse=worse,
                different_peak_speeds=changed_flight,paired_mean=mean(effects),se=stdev(effects)/sqrt(len(effects)))


if __name__=="__main__":
    design=json.loads((FAMILY/"design.json").read_text())
    source=FAMILY/"shot-duration"
    def read(seeds):
        return [json.loads((source/f"seed-{s}.json").read_text()) for s in seeds]
    train=read(design["training_seeds"])
    best=None
    for duration in (2,4,6):
        for field,values in SHOT_FIELDS.items():
            for threshold in values:
                for below in (True,False):
                    rule=dict(field=field,threshold=threshold,below=below)
                    stats=score(train,duration,rule)
                    if stats["positions"]<35 or stats["seeds_better"]<3:
                        continue
                    estimate=stats["paired_mean"]-stats["se"]
                    if best is None or estimate>best[0]:
                        best=estimate,duration,rule,stats
    if best is None:
        raise ValueError("No supported shot-duration condition")
    estimate,duration,rule,stats=best
    validation=read(design["branch_validation_seeds"])
    check=score(validation,duration,rule)
    passed=estimate>0 and check["goals"]>check["tap_goals"] and check["seeds_better"]>check["seeds_worse"]
    report=dict(ticks=duration,rule=rule,training=stats,validation=check,passed=passed,
                all_train={d:score(train,d) for d in (1,2,4,6)},all_validation={d:score(validation,d) for d in (1,2,4,6)})
    save(FAMILY/"shot-duration-selection.json",report)
    print(json.dumps({key:report[key] for key in ("ticks","rule","training","validation","passed")}))
