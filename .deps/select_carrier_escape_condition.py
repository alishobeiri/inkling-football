"""Try a simple situational gate for the escape run, then check it on different hard games."""
from collections import Counter
from math import hypot
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from match_store import load_match,save
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from shot_preparation import metres
from test_carrier_escape_lane import OUT as PARENT,SYSTEM,setup

OUT=PARENT/"conditional"
RULES=("sideways","diagonal_back","wide","central","new_touch","settled","slow","fast")


def conditions(rows,i,turn):
    s=rows[i]["state"];n=s["active"];_,y=metres(s["ball"])
    age=0
    for j in range(i-1,max(-1,i-5),-1):
        if rows[j]["state"]["possession"]!=[0,n]:break
        age+=1
    speed=hypot(*metres(s["ours_direction"][n]))
    return dict(sideways=turn in ("2","8"),diagonal_back=turn in ("1","7"),
                wide=abs(y)>=16,central=abs(y)<16,new_touch=age<3,settled=age>=3,slow=speed<.5,fast=speed>=.5)


def tally(records):
    keys=("gf","ga","own_half_loss","outlet","advanced")
    counts={k:Counter() for k in ("current","read")}
    for r in records:
        for a,c in counts.items():c.update({k:r["arms"][a][k] for k in keys})
    a,b=counts.values();changes=sum(r["chosen"]!=r["tag"]["original"] for r in records)
    gain=b["gf"]-b["ga"]-a["gf"]+a["ga"];saves=a["own_half_loss"]-b["own_half_loss"]
    good=changes>=5 and saves>0 and b["ga"]<=a["ga"] and gain>=0
    return dict(n=len(records),changes=changes,totals=counts,gain=gain,saves=saves,passed=good)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(rules=list(RULES),method=
        "If the broad escaping prompt fails, compare eight prespecified conditions on paired screen openings. Keep rules with at least eight changed choices, strictly fewer own-half losses, no worse 30-second goals against or goal difference. Select on goal difference, then fewer conceded, then turnovers prevented. Freeze the rule before running the untouched next group. Repeat independently on the random sixty only after a pass."))
    if sys.argv[1:2]==["--design"]:return
    if read(PARENT/"screen.json")["passed"]:return
    gs=groups();training={k:[] for k in RULES}
    for p in gs["screen"]:
        rs=read(PARENT/"screen"/p.name.replace("match-","seed-"))["records"]
        if not rs:continue
        rows=load_match(p)["decisions"]
        for r in rs:
            for k,yes in conditions(rows,r["tick"],r["tag"]["turn"]).items():
                if yes:training[k].append(r)
    totals={k:tally(z) for k,z in training.items()}
    eligible=[k for k,v in totals.items() if v["passed"] and v["changes"]>=8]
    def rank(k):
        v=totals[k];a,b=v["totals"].values()
        return v["gain"],a["ga"]-b["ga"],v["saves"]
    rule=max(eligible,key=rank) if eligible else None
    frozen_json(OUT/"training.json",dict(rule=rule,conditions=totals))
    print("Frozen condition",rule,flush=True)
    if not rule:return
    p=gs["second"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            msg=cfg[k+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,cfg[k]["sampler"])
    try:
        for phase in ("second","random"):
            records=collect(gs[phase],phase,cache,OUT,__file__)
            totals=tally(records);save(OUT/(phase+".json"),totals);print(phase,totals,flush=True)
            if not totals["passed"]:break
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():specialist.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);group=sys.argv[3];base=setup(p,group);rule=read(OUT/"training.json")["rule"]
        def filtered(rows,i,original,model,previous=None):
            z=base(rows,i,original,model,previous)
            if z and (previous is not None or conditions(rows,i,z[1]["turn"])[rule]):return z
        reactive.HORIZON=300
        reactive.engine(p,group,OUT,SYSTEM,filtered,ongoing=True,model_path=CARRY/"model.json",
                        observe_possession=True,observe_progress=True,possession_ticks=50)
    else:main()
