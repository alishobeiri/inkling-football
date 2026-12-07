"""Compare the ordinary carry, forward loft and long-pass button at identical hard-match openings."""
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from learn_forward_loft import OUT as LOFT
from match_store import save
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX

OUT=LOFT/"pass-length-comparison"
SYSTEM=("You control @ in our half. Compare a forward carry against a long pass on your current heading. "
        "A long pass is useful when it reaches an onside teammate in space before an opponent can cut it out. "
        "Use the displayed passing lane and pressure to choose one button."+MENU_SUFFIX)


def sources(p,group):
    mode="reference" if group in ("screen","first") else "student"
    src=EXTRA/group if group=="random" else LOFT/(mode+"-replay")/(mode+"-"+group)
    return read(src/p.name.replace("match-","seed-"))["records"]


def offer_for(path,group):
    cases={r["tick"]:r for r in sources(path,group) if r["chosen"]=="h"}
    def offer(rows,i,key,_):
        if key!="6" or i not in cases:return
        s=rows[i]["state"];head=held_key(s);dest=route(s,head,"l")
        if not dest or not dest["shirt"] or dest["offside"] or dest["gain"]<8 or dest["room"]<2:return
        choices=["6=carry straight ahead","l=play the long pass upfield"]
        if (s["steps_left"]+s["active"])%2:choices.reverse()
        text=(f"@ #{s['active']} has possession. On the held heading there is a possible onside teammate "
              f"{dest['gain']:.0f} m upfield, projected room {dest['room']:.1f} m. Nearest opponent along the "
              f"projected route {dest['lane']:.1f} m. The recipient can change before contact. "+" | ".join(choices))
        return text,dict(original=key,options=["6","l"],receiver=dest["shirt"])
    return offer


def main(reference=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,method=
        "Replay the long-pass button on the same sampled opportunities for which a forward carry and a loft are already physically verified. Require a possible onside long-pass target eight or more metres upfield with two metres of projected room. Use actual hosted choices; the incumbent reacts independently for thirty seconds. Compare matched goals, losses and 8m controlled gains across all three action types. Run both separately seeded cohorts for training evidence."))
    gs=groups();p=gs["second"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            msg=cfg[k+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,cfg[k]["sampler"])
    try:
        for g in (("screen","first") if reference else ("second","random")):
            rs=collect(gs[g],g,cache,OUT,__file__)
            old={(r["seed"],r["tick"]):r for p in gs[g] for r in sources(p,g)}
            combined=[]
            for r in rs:
                if r["chosen"]!="l":continue
                prev=old[r["seed"],r["tick"]];assert prev["arms"]["current"]["end_hash"]==r["arms"]["current"]["end_hash"]
                arms={"6":r["arms"]["current"],"h":prev["arms"]["read"],"l":r["arms"]["read"]}
                combined.append(dict(seed=r["seed"],tick=r["tick"],arms={a:{k:z[k] for k in ("gf","ga","own_half_loss","outlet","advanced")} for a,z in arms.items()}))
            totals={k:{m:sum(r["arms"][k][m] for r in combined) for m in ("gf","ga","own_half_loss","outlet","advanced")} for k in ("6","h","l")}
            report=dict(opportunities=len(rs),matched=len(combined),totals=totals)
            save(OUT/(g+"-choices.json"),combined);save(OUT/(g+".json"),report);print(g,report,flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        path=Path(sys.argv[2]);g=sys.argv[3];reactive.HORIZON=300
        reactive.engine(path,g,OUT,SYSTEM,offer_for(path,g),model_path=CARRY/"model.json",observe_possession=True,observe_progress=True,possession_ticks=50)
    else:main("--reference-data" in sys.argv)
