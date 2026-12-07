"""Compare carrying or shooting with an onside pass into the opponent's penalty area."""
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
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
import probe_incoming_receiver_policy as reactive

OUT=BENCH/"shot-creation"/"pass-into-the-box"
SYSTEM=("You control @ attacking the right goal. Choose the better scoring chance. "
        "A teammate in the box can finish if the ball gets through. Compare the pressure, passing lane "
        "and distance to goal with your own chance. Choose one displayed button."+MENU_SUFFIX)


def offer(rows,i,key,_):
    s=rows[i]["state"];n=s["active"]
    if key not in ("6","9","3","s") or not n or s["mode"]!="normal" or s["possession"]!=[0,n]:return
    origin=metres(s["ball"]);head=held_key(s)
    if not 25<origin[0]<52 or not head:return
    if any(o["reply"] in ("s","h","p","l") and o["state"]["possession"]==[0,n] for o in rows[max(0,i-5):i]):return
    own=dist((54.4,0),origin)
    for button in ("p","h"):
        if button=="h" and abs(origin[1])<12:continue
        z=route(s,head,button)
        if not z or not z["shirt"] or z["offside"] or z["room"]<2.5 or (button=="p" and z["lane"]<1.5):continue
        dest=projected(s,"ours",z["shirt"],4);goal_gap=dist((54.4,0),dest)
        if dest[0]<37.9 or abs(dest[1])>17 or goal_gap+3>own:continue
        if button=="h" and abs(dest[1])>=abs(origin[1])-3:continue
        near=min(dist(origin,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        usual="shoot from here" if key=="s" else "carry "+KEY_TO_ACTION[key].replace("_"," ")
        alt="ground pass" if button=="p" else "lofted cross"
        opts=[f"{key}={usual}",f"{button}={alt} on your current heading"]
        if (s["steps_left"]+n)%2:opts.reverse()
        text=(f"@ #{n} has the ball {own:.0f} m from goal. Closest defender {near:.1f} m. Possible onside "
              f"receiver #{z['shirt']} in the box is {goal_gap:.0f} m from goal with {z['room']:.1f} m of "
              f"projected room. Defender clearance along the passing route {z['lane']:.1f} m. "+" | ".join(opts))
        return text,dict(original=key,options=[key,button],receiver=z["shirt"],button=button)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,method="The reference had 148 controlled box entries and 110 in-box shots to Inkling's 94 and 77 on the same twenty hard games. Offer a ground pass before a loft. Both require an onside projected receiver in the opponent box, at least three metres closer to goal, with 2.5 metres of room. A ground route needs 1.5 metres of defender clearance. Allow a high ball only from a wide position to a runner nearer the middle. Compare a single hosted choice with the usual carry or shot, then let Inkling react on both sides for 15 seconds. Up to three distinct opportunities per fixture before first conceding. Require five actual changed buttons, more goals for, no more goals conceded and no fewer teammate outlets on forty training fixtures and independently on forty different hard fixtures."))
    gs=groups();p=gs["screen"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    fs=read(p.parent/"features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl","receipt_outlet"):
        if fs.get(name,{}).get("sampler"):
            system=fs[name+"_system"];cache.specialists[system]=DecisionCache(CACHE,system,fs[name]["sampler"])
    try:
        for phase in ("screen","second"):
            cases=collect(gs[phase],phase,cache,OUT,__file__)
            totals={k:{field:sum(r["arms"][k][field] for r in cases) for field in ("gf","ga","outlet")} for k in ("current","read")}
            swaps=[r for r in cases if r["chosen"]!=r["tag"]["original"]]
            a,b=totals.values();passed=len(swaps)>=5 and b["gf"]>a["gf"] and b["ga"]<=a["ga"] and b["outlet"]>=a["outlet"]
            report=dict(cases=len(cases),changed=len(swaps),ground=sum(r["chosen"]=="p" for r in swaps),
                        crosses=sum(r["chosen"]=="h" for r in swaps),totals=totals,passed=passed)
            save(OUT/(phase+".json"),report);print(phase,report,flush=True)
            if not passed:break
    finally:
        cache.db.close()
        for v in cache.specialists.values():v.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        reactive.engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=CARRY/"model.json",
                        observe_possession=True,possession_ticks=50)
    else:main()
