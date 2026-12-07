"""Compare carrying into a blocked lane with a short, controllable turn into nearby space."""
from math import dist,hypot
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups,OUT as STUDY
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from match_store import save
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected,UNIT
from shot_preparation import metres

OUT=STUDY/"turn-into-space"
SYSTEM=("You control @, the ball carrier. Our goal is left. Choose where to take your next touch. "
        "If a defender can block the path ahead, you can turn sideways into space and look up again. "
        "Compare the two paths and keep the ball out of danger."+MENU_SUFFIX)


def lanes(s,keys):
    n=s["active"]
    origin=metres(s["ours"][n])
    vx,vy=metres(s["ours_direction"][n])
    speed=max(.4,min(.8,hypot(vx,vy)))
    rivals=[i for i,on in enumerate(s["theirs_active"]) if on]
    lanes={}
    for key in keys:
        dx,dy=UNIT[key]
        gaps=[]
        for t in (2,4,6):
            # Keep 1.5 ticks of current momentum when estimating the change in direction.
            pt=(origin[0]+1.5*vx+(t-1.5)*speed*dx,origin[1]+1.5*vy+(t-1.5)*speed*dy)
            if pt[0]<-48 or abs(pt[1])>31:break
            gaps.append(min(dist(pt,projected(s,"theirs",j,t)) for j in rivals))
        if len(gaps)==3:lanes[key]=(min(gaps[1:]),gaps[0])
    return lanes


def setup(path,group):
    seed=int(path.stem[6:])
    ticks={r["tick"] for r in read(CARRY/(group+"-examples.json")) if r["seed"]==seed and r["key"]=="6"}
    def offer(rows,i,original,_,previous=None):
        s=rows[i]["state"];n=s["active"]
        if s["mode"]!="normal" or not n or s["possession"]!=[0,n] or s["score"][1] or original not in UNIT:return
        body=metres(s["ours"][n])
        if body[0] < -43 or body[0]>=0:return
        if previous:
            if i>previous["launch"]+4 or previous["shirt"]!=n or original==previous["turn"]:return
            turn=previous["turn"];options=lanes(s,(original,turn))
            if not {turn,original}<=options.keys() or options[turn][0]<options[original][0]+.45:return
        else:
            if i not in ticks or original!="6":return
            near=min(dist(body,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
            if not 2<=near<=9:return
            options=lanes(s,("6","8","2","7","1"))
            if "6" not in options or options["6"][0]>3.25:return
            turns=[k for k,v in options.items() if k!="6" and v[0]>=options["6"][0]+1.5 and v[1]>.9]
            if not turns:return
            turn=max(turns,key=lambda k:options[k][0]-.35*(UNIT[k][0]<0))
        keys=[original,turn]
        if (s["steps_left"]+n)%2:keys.reverse()
        menu=" | ".join(f"{k}=carry {KEY_TO_ACTION[k].replace('_',' ')}; closest opponent to the projected path {options[k][0]:.1f} m" for k in keys)
        text=f"@ #{n} has possession {54.4+body[0]:.0f} m from our goal line. These are estimated gaps after the next few strides. {menu}"
        return text,dict(original=original,options=[original,turn],turn=turn,launch=previous["launch"] if previous else i,shirt=n)
    return offer


def main():
    OUT.mkdir(exist_ok=True)
    gs=groups()
    frozen_json(OUT/"design.json",dict(system=SYSTEM,groups=["screen","second"],method=
        "At a spaced default forward carry before conceding, select a sideways or diagonally backward escape only when projected rival clearance increases by 1.5 m, there is room inside the lines, and ball is outside the deep central goal area. Allow four more separately chosen directional ticks while the alternative still has a clearance advantage. Compare 30-second goals and five-second own-half turnovers, controlled progress and outlets. Verify both physical continuations. Require at least five changed openings, fewer home losses, no more concessions or lower goal difference in both groups before full matches."))
    p=gs["screen"][0]
    cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sysmsg=cfg[k+"_system"];cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[k]["sampler"])
    try:
        for group in ("screen","second"):
            rs=collect(gs[group],group,cache,OUT,__file__)
            changed=sum(r["chosen"]!=r["tag"]["original"] for r in rs)
            totals={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("gf","ga","own_half_loss","advanced","outlet","followups")} for a in ("current","read")}
            a,b=totals.values()
            passed=changed>=5 and b["own_half_loss"]<a["own_half_loss"] and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"]
            report=dict(n=len(rs),changed=changed,totals=totals,passed=passed)
            save(OUT/(group+".json"),report);print(group,report,flush=True)
            if not passed:break
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():specialist.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        path=Path(sys.argv[2]);group=sys.argv[3];reactive.HORIZON=300
        reactive.engine(path,group,OUT,SYSTEM,setup(path,group),ongoing=True,model_path=CARRY/"model.json",
                        observe_possession=True,observe_progress=True,possession_ticks=50)
    else:main()
