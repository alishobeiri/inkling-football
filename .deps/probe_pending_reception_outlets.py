"""Replay alternative aim decisions with a ground pass already requested on these exact possessions."""
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_outlet_each_reception import OUT as FRESH
from evaluate_inkling import DecisionCache
from match_store import save
from pending_outlet_read import SYSTEM,offer
from play_crowded_warning import read
from play_outlet_each_reception import OUT as STUDY
import probe_incoming_receiver_policy as reactive

OUT=STUDY/"pending-ground-pass"


def main(force=False):
    dest=OUT/"native-aim-comparison" if force else OUT
    dest.mkdir(exist_ok=True)
    if force:
        frozen_json(dest/"design.json",dict(method="The hosted context changed only two of 33 archival openings. Measure the available aim instruction directly by changing just its first button in every eligible state to 6. Compare against the selected h and resume the identical reactive model. Do this in the archived and the independent replication fixtures. These single-button experiments measure action value and do not count as wins or model-chosen changed controls."))
    else:frozen_json(dest/"design.json",dict(system=SYSTEM,method=
        "If the new forward-outlet model has chosen a loft but the same outfield carrier just requested a short or long pass with no observed release, compare reissuing the loft with aiming the pending pass straight upfield. Show both possible ground receivers and the possible loft receiver with offside, room and lane estimates. The same hosted player chooses. Evaluate both responsive paths from the identical native snapshot for 30 seconds and verify every resulting path. Use up to three nonoverlapping positions per fixture regardless of score. Use the 40 archive comparison fixtures for development. If the changes reduce giveaways or raise goal difference with no more giveaways or conceded and no worse goal difference, test the identical read on the disjoint 40-match replication. Require five changed decisions per group."))
    cache=DecisionCache(CACHE,"",(STUDY/"player/sampler-checkpoint.txt").read_text().strip())
    cfg=read(STUDY/"player/features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(name,{}).get("sampler"):
            msg=cfg[name+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,sampler)
    try:
        for group,root,stage in (("archive",STUDY,"screen"),("fresh",FRESH,"fresh")):
            paths=sorted(root.glob(stage+"-*/value/match-*.json"));assert len(paths)==40
            label="aim-"+group if force else group
            rs=collect(paths,label,cache,dest,__file__)
            by_arm={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("gf","ga","own_half_loss","advanced","outlet")}
                    for a in ("current","read")}
            changed=sum(r["chosen"]=="6" for r in rs)
            a,b=by_arm.values();net=(b["gf"]-b["ga"])-(a["gf"]-a["ga"])
            passed=changed>=5 and b["ga"]<=a["ga"] and net>=0 and b["own_half_loss"]<=a["own_half_loss"] and (
                net>0 or b["own_half_loss"]<a["own_half_loss"])
            report=dict(openings=len(rs),changed=changed,totals=by_arm,passed=passed)
            save(dest/(group+".json"),report);print(label,report,flush=True)
            if not passed and not force:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        reactive.HORIZON=300
        force=sys.argv[3].startswith("aim-")
        dest=OUT/"native-aim-comparison" if force else OUT
        reactive.engine(Path(sys.argv[2]),sys.argv[3],dest,SYSTEM,offer,model_path=dest/"design.json",
                        observe_possession=True,observe_progress=True,possession_ticks=50,before_first_concession=False,
                        intervention_key="6" if force else None)
    else:main("--native" in sys.argv)
