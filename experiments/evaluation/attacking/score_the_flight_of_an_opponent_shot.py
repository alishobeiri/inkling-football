"""Use the first observation after shot contact to grade the danger of the shot a defense allowed."""
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path

from compare_clean_defenses import frozen_json
from estimate_the_danger_of_an_opponent_shot import OUT as BEFORE,metrics
from hard_evals import check,read,signature
from learn_interceptions_during_opponent_passes import fit
from locate_first_goals_against_the_sprint_player import OUT as SHOTS
from match_store import save
from receiver_interception_risk import estimate
from shot_preparation import M,metres
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=BEFORE/"initial-flight"


def flight(s):
    bx,by=metres(s["ball"])
    vx,vy=metres(s["ball_direction"])
    kx,ky=metres(s["ours"][0])
    moving=vx<-.05
    goal_time=min(40,(bx+M)/max(.05,-vx))
    mouth_y=by+goal_time*vy
    keeper_time=max(0,min(goal_time,(bx-kx)/max(.05,-vx)))
    gap=abs(by+keeper_time*vy-ky)
    return [float(moving),min(12,max(0,abs(mouth_y)-3.66)),min(12,gap),goal_time,
            min(6,hypot(vx,vy)),min(4,s["ball"][2]),s["ball_direction"][2]]


def packet(job):
    group,p=job
    dest=OUT/group/p.name
    ref=read(SHOTS/group/p.name)
    if dest.exists():
        v=read(dest)
        check(v["source"]==ref["source"],"Shot source changed")
        return v
    shots=[s for s in ref["shots"] if any(r["offset"]==0 for r in s["reads"])]
    rows=[]
    if shots:
        trace=load(trace_path(group,p))
        for e in shots:
            t=e["tick"]
            s,z=trace["states"][t:t+2]
            blocked=any(k["tick"]==t and k["ms"]>e["ms"] and (k["team"],k["shirt"])!=(1,e["shirt"])
                        for k in trace["touches"])
            observable=(z["mode"]=="normal" and s["score"]==z["score"] and z["ball"][0]>-1 and not blocked)
            rows.append(dict(seed=ref["seed"],tick=t,y=int(e["scoring"]),x=flight(z) if observable else None))
    result=dict(source=ref["source"],shots=rows)
    save(dest,result)
    return result


def model(rows):
    return fit([dict(x=r["x"],correct=r["y"]) for r in rows])


def score(rows,ys,flat):
    observed=[r for r in rows if r["x"] is not None]
    return dict(total_shots=len(rows),total_scoring=sum(r["y"] for r in rows),
                flight=metrics(observed,ys),constant=metrics(observed,flat))


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(TRACES/"design.json")["fixtures"]
    check({Path(p).name for p in groups["public"]}.isdisjoint(Path(p).name for p in groups["archived"]),
          "Shared shot training and validation matches")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(BEFORE/"design.json"),
        estimator=signature(Path(fit.__code__.co_filename)),method="After the contact-time model selected a "
        "constant, estimate shot quality using the first visible ball flight, up to 0.1 s after the kick. "
        "Exclude shots if play or score already changed, another player touched the ball in that tick, or "
        "the ball has already crossed our goal line. Use projected goal-mouth and keeper-line separation, "
        "travel time and velocity. This is an outcome metric for a defensive action, available after "
        "the shot. Hold out entire public games, freeze on public, then score the sixty separate fixtures. "
        "For use require both errors below the constant, and at least 80 percent coverage for shots and "
        "scoring shots in each group. Report the full and observable denominators."))
    results={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            rows=[r for g in pool.map(packet,[(group,Path(p)) for p in groups[group]]) for r in g["shots"]]
            observed=[r for r in rows if r["x"] is not None]
            if group=="public":
                ms={}
                for seed in {r["seed"] for r in observed}:
                    train=[r for r in observed if r["seed"]!=seed]
                    ms[seed]=(model(train),sum(r["y"] for r in train)/len(train))
                preds=[estimate(r["x"],ms[r["seed"]][0]) for r in observed]
                const=[ms[r["seed"]][1] for r in observed]
                cfg=model(observed)
                baseline=sum(r["y"] for r in observed)/len(observed)
                frozen_json(OUT/"model.json",dict(model=cfg,constant=baseline))
            else:
                preds=[estimate(r["x"],cfg) for r in observed]
                const=[baseline]*len(observed)
            results[group]=score(rows,preds,const)
    passed=all(v["flight"]["shots"]>=.8*v["total_shots"] and v["flight"]["goals"]>=.8*v["total_scoring"]
               and all(v["flight"][k]<v["constant"][k] for k in ("brier","log_loss")) for v in results.values())
    save(OUT/"results.json",dict(passed=passed,groups=results))
    print(passed,[(g,v["flight"]["shots"],v["flight"]["goals"],v["flight"]["brier"],v["constant"]["brier"])
                  for g,v in results.items()],flush=True)


if __name__=="__main__":
    main()
