"""Ask Inkling whether to move the ball before an at-risk forward carry, from verified game states."""
from collections import Counter
from pathlib import Path
import sys
from audit_pre_receipt_motion import groups
from branch_return_run import collect
from check_pass_before_challenge import OUT as RELEASE, vector as kick_vector
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from fit_clean_win_value import probability
from match_store import load_match,save
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX

OUT=CARRY/"passing-choice"
SYSTEM=("You control @, the ball carrier. Your goal is to score and keep a clean sheet. Read the risk of carrying straight ahead, "
        "the time needed to kick, and the receiver's safety. Use a teammate when that gives him a useful next touch. Choose one displayed button."+MENU_SUFFIX)
def setup_offer(p,g):
    examples=read(CARRY/(g+"-examples.json"));seed=int(p.stem[6:])
    model=read(CARRY/"model.json");release=read(RELEASE/"heads.json")
    ticks={r["tick"]:r for r in examples if r["seed"]==seed and r["key"]=="6"}
    def offer(rows,i,key,_):
        if key!="6" or i not in ticks:return
        risk=float(probability(ticks[i]["x"],model["chosen"]))
        if risk<model["cut"]:return
        s=rows[i]["state"];head=held_key(s)
        if not head:return
        assert s["possession"]==[0,s["active"]] and s["ball"][0]<0
        target=route(s,head,"p")
        if not target or not target["shirt"] or target["offside"] or target["lane"]<1.5 or target["room"]<2.5:return
        chance=float(probability(kick_vector(rows,i,"p"),release["chosen"]))
        if chance<.40:return
        warning=round(10*risk)*10;release_chance=round(10*chance)*10
        a="6=carry straight toward the opponent's goal";b=f"p=short ground pass toward #{target['shirt']}"
        if (s["steps_left"]+s["active"])%2:a,b=b,a
        text=(f"@ #{s['active']} has the ball in our half. On previous forward carries with similar pressure, "
              f"about {warning}% lost the ball in our half within 1 s. Projected first short-pass target #{target['shirt']} "
              f"is onside, {target['gain']:+.0f} m upfield, with {target['room']:.1f} m of space. Closest defender to the pass path "
              f"{target['lane']:.1f} m. Estimated chance the short pass leaves your boot before another player touches it within 1.5 s: "
              f"{release_chance}%. {a} | {b}")
        return text,dict(original=key,options=["6","p"],receiver=target["shirt"],risk=round(risk,3),release=round(chance,3),gain=round(target["gain"],1))
    return offer
def run(output=OUT, system_prompt=SYSTEM, script=__file__, method=None):
    output.mkdir(exist_ok=True)
    fs=groups();phases={k:fs[k] for k in ("second","random")}
    frozen_json(output/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in phases.items()},system=system_prompt,
        method=method or "At up to three separated high-risk right carries per match, offer an immediate grounded pass on the current heading. Require a projected onside outfielder with 2.5m space, 1.5m lane clearance and 40 percent forecast of a kick before another touch. Prompts use predecision evidence only. After the sampled first button both arms play their own fifteen-second decisions. Verify every baseline state and replay alternative buttons. Require at least five changes, fewer three-second own-half losses, no fewer outlets, no additional goals against and no lower net goals on both sets."))
    assert all(read(CARRY/"report.json")[k]["passed"] for k in phases)
    first=phases["second"][0];cache=DecisionCache(CACHE,"",(first.parent/"sampler-checkpoint.txt").read_text().strip());cfg=read(first.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            system=cfg[k+"_system"];cache.specialists[system]=DecisionCache(CACHE,system,cfg[k]["sampler"])
    try:
        for g,paths in phases.items():
            rs=collect(paths,g,cache,output,script);changes=sum(r["chosen"]!="6" for r in rs)
            metrics={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("own_half_loss","outlet","gf","ga")} for a in ("current","read")}
            a,b=metrics.values()
            passed=changes>=5 and b["own_half_loss"]<a["own_half_loss"] and b["outlet"]>=a["outlet"] and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"]
            report=dict(opportunities=len(rs),changed=changes,metrics=metrics,passed=passed);save(output/(g+".json"),report);print(g,report,flush=True)
            if not passed:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];engine(p,g,OUT,SYSTEM,setup_offer(p,g),model_path=CARRY/"model.json",observe_possession=True)
    else:run()
