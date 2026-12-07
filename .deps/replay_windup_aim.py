"""Test whether preserving the original direction through a defensive pass changes its outcome."""
from collections import Counter
from pathlib import Path
import sys

from audit_own_half_losses import OUT as PROJECT
from branch_runner_or_carrier import CACHE
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save
from outlet_windup import windup
from passing_targets import held_key, receiver_on_heading, receivers
from replay_own_half_recovery import SPAN, engine
from replay_recovery_phases import scoring_loss
from replay_scoring_regains import LATEST
from tactical_context import KEYS
from test_archived_tactics_together import OUT as LEAGUE

OUT = PROJECT/"aim-through-pass"
MODES = ("usual", "keep_aim")


def opportunities(game):
    rows = game["decisions"]
    points = {}
    next_start = 0
    for i,r in enumerate(rows[:-SPAN-6]):
        if i < next_start or r["reply"] not in ("p","l","h"):
            continue
        s = r["state"]
        n = s["active"]
        aim = held_key(s)
        if not n or not aim or s["mode"] != "normal" or s["possession"] != [0,n] or s["ball"][0] >= 0:
            continue
        earlier = rows[max(0,i-6):i]
        pending = False
        for prior in reversed(earlier):
            if prior["state"]["possession"] != [0,n] or prior["state"]["mode"] != "normal":
                break
            if prior["reply"] in ("p","l","h","s"):
                pending = True
                break
        if pending:
            continue
        for j in range(i+1,i+6):
            z = rows[j]["state"]
            if not windup([v["state"] for v in rows[i:j+1]],n) or held_key(z) != aim:
                break
            button = rows[j]["reply"]
            if (button in KEYS or button=="x") and button != aim:
                mx,my,targets = receivers(s,rows[i-1]["state"] if i else None)
                target = receiver_on_heading(mx,my,targets,aim,{"p":.16,"l":.38,"h":.44}[r["reply"]])[0]
                points[j] = dict(shirt=n, kick=r["reply"], direction=aim, target=target,
                                 after_request=j-i, original=button)
                next_start=j+SPAN
                break
            if button in ("p","l","h","s"):
                break
    return points


def opening_button(mode,h,states,f):
    if h+f["after_request"] <= 6 and windup(states,f["shirt"]):
        return f["direction"]
    return None


def pass_outcome(states,f):
    result = "unresolved"
    for s in states[1:51]:
        if s["score"] != states[0]["score"] or s["mode"] != "normal":
            result="stoppage"
            break
        team,n=s["possession"]
        if team==1:
            result="opponent"
            break
        if team==0 and n!=f["shirt"]:
            result="named" if n==f["target"] else "other_teammate"
            break
    return dict(**scoring_loss(states), teammate=result in ("named","other_teammate"),
                named=result=="named", intercepted=result=="opponent", stoppage=result=="stoppage")


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="pass_windup")
    else:
        OUT.mkdir(exist_ok=True)
        sets=dict(development=sorted((LEAGUE/"development/offside").glob("match-*.json")),
                  confirmation=sorted((LEAGUE/"confirmation/offside").glob("match-*.json")))
        assert len(sets["development"])==24 and len(sets["confirmation"])==40
        assert len({p.name for files in sets.values() for p in files})==64
        save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in sets.items()},method=
             "From an outfielder's fresh own-half pass with an existing direction, take the first recorded "
             "attempt to change direction before detected release. Fork that exact state. Keep the pass's "
             "original direction until release or 0.6 s from the request, then hand back to hosted Inkling. "
             "Keep the complete original trajectory as the control. Native auto-target selection can be revised "
             "at ball contact. Measure teammate receipt within 5 s, interception and all 15 s scoring. "
             "Require more teammate receipts, no additional interceptions or concessions and 90% of goals "
             "scored before a full-match prompt trial. Count the estimated named receiver separately."))
        cache=DecisionCache(CACHE,"",(LATEST/"sampler-checkpoint.txt").read_text().strip())
        try:
            for stage,files in sets.items():
                rs=collect(files,stage,cache,OUT,__file__)
                metrics=("teammate","named","intercepted","stoppage","goal_after_giveaway","ga","gf","box_after_loss")
                groups={m:Counter({k:sum(r["outcomes"][m][k] for r in rs) for k in metrics}) for m in MODES}
                a,b=groups["keep_aim"],groups["usual"]
                passed=(a["teammate"]>b["teammate"] and a["intercepted"]<=b["intercepted"] and a["ga"]<=b["ga"]
                        and a["goal_after_giveaway"]<=b["goal_after_giveaway"] and a["gf"]>=.9*b["gf"])
                save(OUT/(stage+".json"),dict(attempts=len(rs),metrics=groups,passed=passed))
                print(stage,len(rs),groups,passed,flush=True)
                if not passed:
                    break
            save(OUT/"decision.json",dict(stage=stage,eligible=passed))
        finally:
            cache.db.close()
