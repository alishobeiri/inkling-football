"""Estimate the advantage of turning first from two independently simulated actions per state."""
from collections import Counter
from math import dist

import numpy as np

from audit_pre_receipt_motion import groups
from check_target_after_turn import forecasts
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_first_ground_pass_aim import OUT as BASE
from rank_forward_pass_targets import OUT as TARGET
from short_pass_projection import UNIT
from shot_preparation import metres

OUT=BASE/"learned-turn-value"


def features(rows,i,tag,model):
    s=rows[i]["state"]
    body=metres(s["ours"][s["active"]])
    gap=min(dist(body,metres(p)) for p,a in zip(s["theirs"],s["theirs_active"]) if a)
    heading=held_key(s)
    turn=tag["turn"]
    a=route(s,heading,"p")
    b=route(s,turn,"p")
    top_a,_=forecasts(rows,i,heading,a["shirt"],model)
    top_b,_=forecasts(rows,i,turn,b["shirt"],model)
    alignment=np.dot(UNIT[heading],UNIT[turn])
    return [gap,float(alignment),b["gain"]-a["gain"],b["lane"]-a["lane"],int(top_a[0]!=top_b[0])]


def reward(arm):
    return arm["gf"]-arm["ga"]-.125*arm["own_half_loss"]+.05*arm["advanced"]


def examples(stage):
    model=read(TARGET/"model.json")
    records=[]
    for path in groups()[stage]:
        name=path.name.replace("match-","seed-")
        original=read(BASE/stage/name)["records"]
        if not original:
            continue
        extra={r["tick"]:r for r in read(BASE/"ranked-destinations"/stage/name)["records"]}
        rows=load_match(path)["decisions"]
        for r in original:
            turn=r if r["chosen"]!="p" else extra.pop(r["tick"])
            assert r["arms"]["current"]["end_hash"]==turn["arms"]["current"]["end_hash"]
            records.append(dict(seed=r["seed"],tick=r["tick"],x=features(rows,r["tick"],r["tag"],model),
                chose_turn=r["chosen"]!="p",immediate=r["arms"]["current"],turn=turn["arms"]["read"]))
        assert not extra
    return records


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(
        reward="Goal difference over the next 30 simulated seconds, minus 0.125 for a five-second own-half turnover and plus 0.05 for advancing eight metres in that possession.",
        method="Train on the original 33 positions using both verified actions at every position. Fixed ridge penalty eight on five standardized predecision facts (opponent gap, turn angle, change in upfield distance and lane clearance, and whether the learned likely target changes). The intercept is the train mean. On the distinct 26 others offer the original hosted turn choice only for positive predicted advantage; otherwise keep the originally chosen immediate pass. Compare actual outcomes with both original policies. Require at least three hosted turns, at least three suppressed turns, no worse goal difference or concessions and at least as few home giveaways as both alternatives, with an improvement in concession or own-half loss over each before pursuing full games. Also report ungated action-value picks and the hindsight best-arm return as diagnostics."))
    train=examples("screen")
    x=np.asarray([r["x"] for r in train])
    means=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    z=(x-means)/scale
    y=np.asarray([reward(r["turn"])-reward(r["immediate"]) for r in train])
    intercept=float(y.mean())
    w=np.linalg.solve(z.T@z+8*np.eye(z.shape[1]),z.T@(y-intercept))
    save(OUT/"model.json",dict(mean=means.tolist(),scale=scale.tolist(),weights=w.tolist(),intercept=intercept))
    reports={}
    for stage,rows in (("screen",train),("second",examples("second"))):
        results={k:Counter() for k in ("immediate","single","gated","value_only","hindsight")}
        cut=used=0
        cases=[]
        for r in rows:
            advantage=float(intercept+np.clip((r["x"]-means)/scale,-4,4)@w)
            allowed=advantage>0
            chosen=r["chose_turn"]
            used+=bool(allowed and chosen)
            cut+=bool(not allowed and chosen)
            best=reward(r["turn"])>reward(r["immediate"])
            for k,v in dict(immediate=False,single=chosen,gated=allowed and chosen,value_only=allowed,hindsight=best).items():
                arm=r["turn"] if v else r["immediate"]
                results[k].update({m:arm[m] for m in ("gf","ga","own_half_loss","advanced","outlet")})
            cases.append(dict(seed=r["seed"],tick=r["tick"],estimated=round(advantage,4),actual=round(reward(r["turn"])-reward(r["immediate"]),4)))
        def better(a,b):
            return (b["gf"]-b["ga"]>=a["gf"]-a["ga"] and b["ga"]<=a["ga"] and b["own_half_loss"]<=a["own_half_loss"]
                    and (b["ga"]<a["ga"] or b["own_half_loss"]<a["own_half_loss"]))
        reports[stage]=dict(n=len(rows),hosted_turns=used,suppressed=cut,results=results,
            eligible=bool(used>=3 and cut>=3 and all(better(results[k],results["gated"]) for k in ("immediate","single"))))
        save(OUT/(stage+"-estimates.json"),cases)
    save(OUT/"decision.json",dict(groups=reports,eligible=reports["second"]["eligible"]))
    print(reports,flush=True)


if __name__=="__main__":
    main()
