"""Grade what each pressing choice lets the opponent shoot, using the verified initial-flight model."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from close_an_unopposed_central_run import HOLD
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_pressure_before_shooting_range import ARMS,OUT as PRESS,WINDOW,measure
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from match_store import save
from receiver_interception_risk import estimate
from score_the_flight_of_an_opponent_shot import OUT as FLIGHT,flight,model
from trace_the_sprint_players_matches import OUT as TRACES,load,trace_path


OUT=PRESS/"shot-quality"


@lru_cache(maxsize=1)
def training():
    return [r for f in (FLIGHT/"public").glob("match-*.json") for r in read(f)["shots"] if r["x"] is not None]


def grade(s,future,touches,cfg):
    stop=next((i for i,z in enumerate(future,1) if z["mode"]!="normal" or z["score"]!=s["score"]
               or z["possession"][0]==0),len(future))
    results=[]
    for k in touches:
        if k["tick"]>=stop or (k["team"],k["action"],k["kind"])!=(1,8,0):
            continue
        z=future[k["tick"]]
        blocked=any(other["tick"]==k["tick"] and other["ms"]>k["ms"] and
                    (other["team"],other["shirt"])!=(1,k["shirt"]) for other in touches)
        observable=z["mode"]=="normal" and z["score"]==s["score"] and z["ball"][0]>-1 and not blocked
        results.append(dict(step=k["tick"],shirt=k["shirt"],risk=estimate(flight(z),cfg) if observable else None))
    return results


def inspect(job):
    group,path=job
    packet=PRESS/group/path.name
    out=OUT/group/path.name
    stamp=signature(packet)
    if out.exists():
        result=read(out)
        check(result["stamp"]==stamp,"Different press choices")
        return result
    data=read(packet)
    seed=data["seed"]
    cfg=(model([r for r in training() if r["seed"]!=seed]) if group=="public" else read(FLIGHT/"model.json")["model"])
    records=[dict(tick=e["tick"],arms={k:[] for k in ARMS}) for e in data["events"]]
    needed={e["tick"]:(e,row) for e,row in zip(data["events"],records,strict=True) if any(a["shot"] for a in e["arms"].values())}
    if needed:
        api=observer()
        from football_loop import state
        g=verified_game(path.parent,seed)
        fs=dict(g["features"],pressure=True)
        trace=load(trace_path(group,path))
        check(data["source"]==signature(trace_path(group,path)),"Different baseline for the pressure replay")
        with simulator_slot(),TemporaryDirectory() as temp:
            env,keys,ids=setup(dict(g,features=fs),path)
            log=Path(temp)/"contacts"
            try:
                raw=env.reset()[0]
                for t in range(max(needed)+1):
                    if t in needed:
                        e,row=needed[t]
                        s=state(raw,g["view"],fs)
                        check(s==trace["states"][t],"Different original defensive warning")
                        snap=env.get_state()
                        for k,button in ARMS.items():
                            prior=e["arms"][k]
                            if not prior["shot"]:
                                continue
                            seq=list(trace["tape"][t:t+WINDOW])
                            if button:
                                seq[0]=button
                                seq[4]=HOLD[button][1] if button in HOLD else "5"
                            env.set_state(snap)
                            check(api.football_audit_open(bytes(log))==0,"Cannot observe shot contacts")
                            try:
                                future=[]
                                for j,b in enumerate(seq):
                                    api.football_audit_step(j)
                                    future.append(state(env.step(ids[keys[b]])[0][0],g["view"],fs))
                            finally:
                                api.football_audit_open(None)
                            touches=physical_log(log.read_text().splitlines())
                            recalculated=measure(s,future,touches)
                            check(all(prior[a]==v for a,v in recalculated.items()),"Prior pressure result did not reproduce")
                            row["arms"][k]=grade(s,future,touches,cfg)
                            check(bool(row["arms"][k])==prior["shot"],"Shot label differs from replay")
                        env.set_state(snap)
                    raw=env.step(ids[keys[trace["tape"][t]]])[0][0]
            finally:
                env.close()
    result=dict(seed=seed,stamp=stamp,records=records)
    save(out,result)
    return result


def main():
    check(read(FLIGHT/"results.json")["passed"],"Initial-flight model failed held-out shots")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),press=signature(PRESS/"design.json"),
        risk=signature(FLIGHT/"model.json"),method="Score shots physically released after each of four "
        "paired pressing controls in the existing six-second drill. Reproduce goal, regain and shot labels "
        "on each branch with a shot. Rate the first observed flight using a model excluding the current "
        "match on public and the frozen public model on archive. Preserve unobservable flights separately. "
        "A shotless branch has zero shot risk. Report summed predicted goals only for observable shots "
        "and also on the positions where every arm is fully observable. These scores grade actions after play."))
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            records=[e for p in pool.map(inspect,[(group,Path(p)) for p in paths]) for e in p["records"]]
        cohorts={"all":records,"all options observed":[e for e in records if all(
            shot["risk"] is not None for arm in e["arms"].values() for shot in arm)]}
        result={}
        for name,cohort in cohorts.items():
            totals={k:Counter() for k in ARMS}
            for e in cohort:
                for k,shots in e["arms"].items():
                    totals[k].update(shots=len(shots),missing=sum(v["risk"] is None for v in shots),
                                     expected_on_observed=sum(v["risk"] for v in shots if v["risk"] is not None))
            result[name]=dict(positions=len(cohort),arms=totals)
        save(OUT/(group+"-result.json"),result)
        print(group,result,flush=True)


if __name__=="__main__":
    main()
