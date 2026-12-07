"""Compare short, state-checked shooting-lane coverage with the usual hard-match defence."""
from collections import Counter
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_incoming_receiver import OUT as FORECAST, sources
from match_store import save
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX
from screen_incoming_lane import read_lane

OUT = FORECAST/"current-defender-screen"
SYSTEM = ("You control @, an outfielder defending the left goal. Watch the flight of the pass and the likely "
          "receiver. Judge whether to take the ball or stay at your depth and block the lane to goal. "
          "Choose one displayed button. The geometry is an estimate. Reassess as the ball moves."+MENU_SUFFIX)


def main():
    OUT.mkdir(exist_ok=True)
    src = sources()
    groups = {"development":src["tune"][30:70], "confirmation":src["held"][30:70]}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},system=SYSTEM,
        method="In up to three nonoverlapping opportunities per pitch, the current outfielder may cover the receiver's shooting line while retaining depth. Compare projected distance to the block and reception under each button. Allow at most six further live choices during the same flight, ending when a touch, shirt change, covered lane, equal projected movement or decision to return to ordinary play occurs. Both sides play on independently for fifteen seconds. Require at least five changed starts, fewer concessions, no worse net goals, and fewer actual open receptions or more interceptions in both separate groups before trying full matches."))
    p=groups["development"][0]
    cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sysmsg=cfg[k+"_system"]
            cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[k]["sampler"])
    try:
        for phase, paths in groups.items():
            records=collect(paths,phase,cache,OUT,__file__)
            totals={}
            for arm in ("current","read"):
                counter=Counter()
                for row in records:
                    z=row["arms"][arm];touch=z["contact"] or {}
                    counter.update(gf=z["gf"],ga=z["ga"],followups=z["followups"],interceptions=touch.get("type")=="us",
                                   open_receptions=touch.get("type")=="target" and not touch.get("screened"))
                totals[arm]=counter
            changed=sum(row["chosen"]!=row["tag"]["original"] for row in records)
            a,b=totals["current"],totals["read"]
            good=(changed>=5 and b["ga"]<a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"] and
                  (b["open_receptions"]<a["open_receptions"] or b["interceptions"]>a["interceptions"]))
            result=dict(opportunities=len(records),changed=changed,totals=totals,passed=good)
            save(OUT/(phase+".json"),result);print(phase,result,flush=True)
            if not good:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,read_lane,True)
    else:main()
