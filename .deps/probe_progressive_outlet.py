"""Check whether passing across two plausible destinations progresses a settled own-half buildup."""
from pathlib import Path
import sys
import numpy as np
from audit_pre_receipt_motion import groups
from branch_return_run import collect
from check_pass_before_challenge import OUT as RELEASE
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_carrier_turnover_value import OUT as CARRY
from fit_clean_win_value import probability
from fit_safe_ground_outlet import OUT as RETAIN,facts
from match_store import save
from moving_offside import projection
from native_pass_target import dist as probabilities
from onside_passing import margin
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from rank_forward_pass_targets import OUT as TARGET,features
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
OUT=TARGET/"progressive-pass"
SYSTEM=("You control @ in your own half. Compare carrying toward their goal with playing the ball forward before pressure arrives. "
        "A useful pass puts a teammate in space to continue the attack. The exact target can change during the kick. Choose one displayed button."+MENU_SUFFIX)
def setup_offer(path,group):
    seed=int(path.stem[6:]);ticks={r["tick"]:r for r in read(CARRY/(group+"-examples.json")) if r["seed"]==seed and r["key"]=="6"}
    cm=read(CARRY/"model.json")["chosen"];pm=read(RETAIN/"model.json")["chosen"];km=read(RELEASE/"heads.json")["chosen"];tm=read(TARGET/"model.json")
    def offer(rows,i,key,_):
        if key!="6" or i not in ticks:return
        r=ticks[i];risk=float(probability(r["x"],cm));s=rows[i]["state"];head=held_key(s)
        if risk>=.12 or not head:return
        target=route(s,head,"p")
        if not target:return
        x,m=features(rows,i,target["shirt"]);z=np.clip((x-tm["mean"])/tm["scale"],-5,5)
        odds=probabilities(z[None],m[None],np.array(tm["weights"]))[0];a,b=np.argsort(-odds)[:2].tolist()
        if not a or not b or odds[a]+odds[b]<.58:return
        ball=metres(s["ball"]);gains={n:projected(s,"ours",n,4)[0]-ball[0] for n in (a,b)}
        if min(gains.values())<4 or sum(gains[n]*odds[n] for n in (a,b))/(odds[a]+odds[b])<8:return
        if any(max(margin(s,n),projection(s,n,4))>0 for n in (a,b)):return
        retain=float(probability(facts(rows,i,km,target),pm))
        if retain<.43:return
        poss=" or ".join(f"#{n} ({gains[n]:+.0f} m upfield)" for n in (a,b))
        opts=["6=carry forward","p=play an early short pass"]
        if (s["steps_left"]+s["active"])%2:opts.reverse()
        text=(f"You control @ #{s['active']} in our half, opponent {r['x'][0]:.1f} m away. You have time to carry. "
              f"The two likeliest receivers for a short ground pass are {poss}, both onside now. Together they account for "
              f"about {round((odds[a]+odds[b])*10)*10}% of similar actual kicks. Estimated chance of passing and keeping the ball "
              f"through the next touch: {round(retain*10)*10}%. "+" | ".join(opts))
        return text,dict(original=key,options=["6","p"],receiver=a,second=b,risk=round(risk,3),retained=round(retain,3))
    return offer
def main():
    OUT.mkdir(exist_ok=True);data=groups();phases={k:data[k] for k in ("first","random")}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in phases.items()},system=SYSTEM,
        method="Use settled forward carries below 12 percent forecast dispossession, disjoint from the early safety cue. Require two likely onside progressive outfield recipients, at least four metres gained with either and eight metres on average, combined target probability 58 percent, and 43 percent predicted for a retained short pass. Let both paths react for fifteen seconds. In both cohorts require five changed plays, more controlled 8m advances in three seconds, no fewer outlets, no extra own-half losses, no additional goals against, and nondecreasing net goals."))
    p=phases["first"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip());cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            system=cfg[k+"_system"];cache.specialists[system]=DecisionCache(CACHE,system,cfg[k]["sampler"])
    try:
        for group,ps in phases.items():
            rs=collect(ps,group,cache,OUT,__file__);changed=sum(r["chosen"]=="p" for r in rs)
            totals={a:{k:sum(r["arms"][a][k] for r in rs) for k in ("gf","ga","own_half_loss","outlet","advanced")} for a in ("current","read")}
            a,b=totals.values();ok=changed>=5 and b["advanced"]>a["advanced"] and b["outlet"]>=a["outlet"] and b["own_half_loss"]<=a["own_half_loss"] and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"]
            out=dict(n=len(rs),changed=changed,totals=totals,passed=ok);save(OUT/(group+".json"),out);print(group,out,flush=True)
            if not ok:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);g=sys.argv[3];engine(p,g,OUT,SYSTEM,setup_offer(p,g),model_path=TARGET/"model.json",observe_possession=True,observe_progress=True)
    else:main()
