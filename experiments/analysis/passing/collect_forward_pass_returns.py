"""Collect both pass outcomes in student-selected situations without reference-policy filtering."""
from pathlib import Path
from random import Random
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from learn_forward_loft import OUT as LOFT
from play_crowded_warning import read
from probe_forward_loft import SYSTEM,setup_offer
import probe_incoming_receiver_policy as reactive

OUT=LOFT/"unfiltered-return-samples"


def run():
    OUT.mkdir(exist_ok=True);paths=groups()["random"];names=[p.name for p in paths];Random(95027).shuffle(names)
    frozen_json(OUT/"design.json",dict(train=names[:30],tune=names[30:40],holdout=names[40:],system=SYSTEM,
        method="Use the fixed student forecast without teacher filtering to observe both forward pass and carry simulator returns on sixty independent hard opponents. Allocate thirty fixtures to training, ten to tuning and twenty to final replication before inspecting these returns. When the model selects the ordinary carry this record is not a matched pair of distinct buttons."))
    p=paths[0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            msg=cfg[k+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,cfg[k]["sampler"])
    try:
        rs=collect(paths,"random",cache,OUT,__file__)
        print("Independent openings",len(rs),"distinct paired decisions",sum(r["chosen"]=="h" for r in rs),flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];reactive.HORIZON=300
        reactive.engine(p,g,OUT,SYSTEM,setup_offer(p,g,"student"),model_path=CARRY/"model.json",
                        observe_possession=True,observe_progress=True,possession_ticks=50)
    else:run()
