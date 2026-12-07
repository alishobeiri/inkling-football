"""Compare the next native choice after Inkling requests an upfield pass in its own half."""
from math import dist
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from benchmark_reference_hard import OUT as BENCH
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from match_store import save
from outlet_windup import windup
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres

OUT=BENCH/"forward-pass-commitment"
SYSTEM=("You control @. Our goal is left. You have just requested a forward high pass. Read the space "
        "at the possible receiver and the pressure on the passer. Choose whether to continue the pass "
        "request or use the other displayed control."+MENU_SUFFIX)


def offer(rows,i,original,_):
    if not i or original=="h" or rows[i-1]["reply"]!="h":return
    s=rows[i]["state"];prior=rows[i-1]["state"];n=s["active"]
    if (not n or prior["active"]!=n or prior["possession"]!=[0,n] or prior["mode"]!="normal"
            or prior["ball"][0]>=0 or s["ball"][0]>=0 or not windup((prior,s),n)):return
    # Only the first tick following a fresh request; avoid reclassifying repeated presses.
    for old in reversed(rows[max(0,i-7):i-1]):
        if old["state"]["possession"]!=[0,n] or old["state"]["mode"]!="normal":break
        if old["reply"] in ("h","l","p","s"):return
    head=held_key(s)
    if head not in ("6","3","9") or head!=held_key(prior):return
    target=route(s,head,"h")
    if not target or not target["shirt"] or target["offside"] or target["gain"]<8 or target["room"]<2:return
    if original not in KEY_TO_ACTION:return
    body=metres(s["ours"][n])
    pressure=min(dist(body,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    choices=[f"{original}={KEY_TO_ACTION[original].replace('_',' ')}","h=continue the forward high-pass request"]
    if (n+s["steps_left"])%2:choices.reverse()
    text=(f"@ #{n} still has the ball. High pass requested 0.1 s ago, with no visible release yet. "
          f"Nearest opponent {pressure:.1f} m. On the current heading a possible onside teammate is "
          f"{target['gain']:.0f} m upfield with {target['room']:.1f} m of projected room. "+" | ".join(choices))
    return text,dict(original=original,options=[original,"h"],receiver=target["shirt"],passer=n)


def results(records):
    stats={a:{k:sum(r["arms"][a][k] for r in records) for k in ("gf","ga","own_half_loss","outlet","advanced")}
           for a in ("current","read")}
    a,b=stats.values();changes=sum(r["chosen"]=="h" for r in records)
    good=changes>=5 and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"] and (
            b["own_half_loss"]<a["own_half_loss"] or b["gf"]-b["ga"]>a["gf"]-a["ga"])
    return dict(opportunities=len(records),changes=changes,totals=stats,passed=good)


def run():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,groups=["screen","second"],method=
        "Keep the carrier's first chosen high pass fixed. At the immediately following decision compare his planned control with repeating the request, only when the same advancing aim still has a possible onside outfielder eight metres ahead with two metres of room. Both arms react for 30 seconds. Verify actual kicks and next touches independently. Require at least five changes, no worse conceded or goal difference, and lower five-second own-half losses or higher goal difference on both cohorts before full matches."))
    gs=groups();p=gs["screen"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            msg=cfg[k+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,cfg[k]["sampler"])
    try:
        for stage in ("screen","second"):
            rs=collect(gs[stage],stage,cache,OUT,__file__);report=results(rs)
            save(OUT/(stage+".json"),report);print(stage,report,flush=True)
            if not report["passed"]:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];reactive.HORIZON=300
        reactive.engine(p,g,OUT,SYSTEM,offer,model_path=CARRY/"model.json",observe_possession=True,observe_progress=True,possession_ticks=50)
    else:run()
