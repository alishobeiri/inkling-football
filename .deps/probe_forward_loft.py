"""Compare an upfield loft with a habitual carry on coached and distilled hard-game openings."""
from pathlib import Path
import sys
from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from fit_clean_win_value import probability
from label_hard_carrier_decisions import OUT as LABEL
from learn_forward_loft import OUT as STUDY,scene
from match_store import save
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX
from player_context import KEY_TO_ACTION
SYSTEM=("You control @ with the ball in your own half. A loft is useful when it sends the ball over a defender "
        "toward an onside teammate upfield. Keep carrying if the landing area is poor or the ground route is open. "
        "Choose one displayed button."+MENU_SUFFIX)
def setup_offer(path,group,mode):
    seed=int(path.stem[6:])
    if mode=="reference":
        ticks={r["tick"]:r for r in read(LABEL/group/path.name) if r["button"]=="h"}
    else:
        ticks={r["tick"]:r for r in read(CARRY/(group+"-examples.json")) if r["seed"]==seed and r["key"]=="6"}
    model=read(STUDY/"model.json") if mode=="student" else None
    def offer(rows,i,key,_):
        if key!="6" or i not in ticks:return
        z=scene(rows,i)
        if not z:return
        x,target,head,blockers=z
        if mode=="reference" and ticks[i]["aim"] not in (None,head):return
        if mode=="student" and float(probability(x,model["chosen"]))<model["cut"]:return
        if target["room"]<2 or not blockers:return
        s=rows[i]["state"];opts=["6=run straight upfield","h=loft ahead on your current heading"]
        if (s["steps_left"]+s["active"])%2:opts.reverse()
        text=(f"@ #{s['active']} controls the ball in our half, headed {KEY_TO_ACTION[head].replace('_',' ')}. "
              f"{blockers} opponent{'s' if blockers!=1 else ''} in the forward channel. A potential onside landing option is "
              f"{target['gain']:.0f} m ahead, with {target['room']:.1f} m of projected space. The recipient depends on your aim at contact. "
              +" | ".join(opts))
        return text,dict(original=key,options=["6","h"],receiver=target["shirt"],aim=head,advance=round(target["gain"],1))
    return offer
def main(mode):
    folder=STUDY/(mode+"-replay");folder.mkdir(exist_ok=True,parents=True)
    if mode=="student":assert read(STUDY/"report.json")["second"]["passed"]
    gs=groups();phases=("screen","first") if mode=="reference" else ("second","random")
    frozen_json(folder/"design.json",dict(groups={k:[p.name for p in gs[k]] for k in phases},system=SYSTEM,
        method="Test forward lofts only when the heading is already forward, a defender lies in the forward channel, and a projected onside outfielder is at least eight metres ahead with two metres of space. In the reference test the label comes from the exact eight native observations; in the student test an offline classifier supplies the opportunity without the teacher. Inkling chooses the native button and responds independently for thirty seconds. Credit matched goals, and five-second own-half losses, teammate outlets and controlled 8m gains. Require at least five changes, no extra conceded, higher goal difference, and no increase in own-half losses in both groups."))
    p=gs[phases[0]][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip());cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sysmsg=cfg[k+"_system"];cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[k]["sampler"])
    # collect launches this file with a group string; encode the evaluation arm in that string.
    try:
        for phase in phases:
            if mode=="reference":
                from time import monotonic,sleep
                deadline=monotonic()+900
                while not all((LABEL/phase/p.name).is_file() for p in gs[phase]):
                    if monotonic()>deadline:raise TimeoutError("Reference labels are incomplete")
                    sleep(2)
            group=mode+"-"+phase;rs=collect(gs[phase],group,cache,folder,__file__);changed=sum(r["chosen"]=="h" for r in rs)
            totals={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("gf","ga","own_half_loss","outlet","advanced")} for a in ("current","read")}
            a,b=totals.values();ok=changed>=5 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>a["gf"]-a["ga"] and b["own_half_loss"]<=a["own_half_loss"]
            report=dict(n=len(rs),changed=changed,totals=totals,passed=ok);save(folder/(phase+".json"),report);print(mode,phase,report,flush=True)
            if not ok:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);group=sys.argv[3];mode,phase=group.split("-");reactive.HORIZON=300
        reactive.engine(p,group,STUDY/(mode+"-replay"),SYSTEM,setup_offer(p,phase,mode),model_path=CARRY/"model.json",observe_possession=True,observe_progress=True,possession_ticks=50)
    else:main(sys.argv[1])
