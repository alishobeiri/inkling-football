"""Let Inkling compare a contested pass with a moving first touch and measure both reactions."""
from collections import Counter
from pathlib import Path
import sys

from branch_return_run import collect
from check_pass_before_challenge import KICKS,OUT as FORECAST,vector
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_clean_win_value import probability
from fit_crowded_regain_warning import fixtures
from match_store import save
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from probe_incoming_receiver_policy import engine
from regain_first_heading import exits
from sampling_protocol import MENU_SUFFIX

OUT=FORECAST/"kick-or-escape"
SYSTEM=("You control @ with the ball in your own half. Read the pressure on the passer separately "
        "from danger at the receiver. A pass request needs foot contact. Play the ball if the outlet "
        "is worth the risk. Otherwise turn with the ball if space opens away from the challenger. "
        "Choose one displayed button."+MENU_SUFFIX)


def offer(rows,i,key,model):
    s=rows[i]["state"];n=s["active"]
    if key not in KICKS or not n or s["ball"][0]>=0 or not initial_request(rows,i):return
    x=vector(rows,i,key);prob=float(probability(x,model["chosen"]))
    if prob>=model["cut"]:return
    escape,_,room,_=exits(s)
    if not escape:return
    head=held_key(s);receiver=route(s,head,key) if head else None
    intended=(f"Likely target #{receiver['shirt']}, {receiver['room']:.1f} m of room, "
              f"{receiver['lane']:.1f} m between the projected pass and nearest defender"
              +(", possible offside" if receiver["offside"] else "")+". ") if receiver else "Target uncertain. "
    options=[f"{key}=request {KICKS[key]}",f"{escape}=turn {KEY_TO_ACTION[escape].replace('_',' ')}, projected space {room[escape]:.1f} m"]
    if (n+s["steps_left"])%2:options.reverse()
    text=(f"Our goal is left. @ #{n} controls the ball. Closest opponent {x[2]:.1f} m. "
          f"Estimated chance this pass leaves your boot before another player touches it within 1.5 s: "
          f"{round(prob*10)*10}%. "+intended+" | ".join(options))
    return text,dict(original=key,alternative=escape,options=[key,escape],release=round(prob,3))


METHOD="At up to three distinct own-half pass requests with below-cutoff estimated chance of an actual kick, compare the planned pass with a turn into projected space. Inkling chooses the first button, then reacts independently to both branches for fifteen seconds. Confirm native endpoint hashes. Require five changed starts, fewer three-second own-half losses, no increase in concessions and at least the existing goal difference in both sets before full matches."

def main(output=OUT,system=SYSTEM,method=METHOD,script=__file__,groups=None,pass_comparison=False):
    assert read(FORECAST/"first.json")["qualified"]
    output.mkdir(exist_ok=True);paths=fixtures()["held"]
    if groups is None:groups={"development":paths[:30],"confirmation":paths[30:60]}
    frozen_json(output/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},system=system,method=method))
    p=next(iter(groups.values()))[0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            sysmsg=cfg[k+"_system"];cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cfg[k]["sampler"])
    try:
        for phase,ps in groups.items():
            rows=collect(ps,phase,cache,output,script);changes=sum(r["chosen"]!=r["tag"]["original"] for r in rows)
            totals={}
            for arm in ("current","read"):
                c=Counter()
                for r in rows:c.update({k:r["arms"][arm][k] for k in ("gf","ga","own_half_loss","outlet")})
                totals[arm]=c
            a,b=totals.values()
            possession=(b["own_half_loss"]<=a["own_half_loss"] and b["outlet"]>a["outlet"]) if pass_comparison else b["own_half_loss"]<a["own_half_loss"]
            good=(changes>=5 and possession and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"])
            result=dict(opportunities=len(rows),changes=changes,totals=totals,passed=good)
            save(output/(phase+".json"),result);print(phase,result,flush=True)
            if not good:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=FORECAST/"heads.json",observe_possession=True)
    else:main()
