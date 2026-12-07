"""Distinguish a rival's imminent reception from a loose ball nobody is about to control."""
from pathlib import Path

from compare_clean_defenses import frozen_json
from forecast_our_next_touch_before_switching import OUT as DATA, grade
from hard_evals import check, read, signature
from learn_interceptions_during_opponent_passes import fit
from match_store import save
from receiver_interception_risk import estimate
from trace_the_sprint_players_matches import OUT as TRACES


OUT=DATA/"opponent"


def main():
    check(read(DATA/"results.json")["passed"],"Our next-control estimator failed")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),data=signature(DATA/"design.json"),
        method="On exactly the registered loose-ball observations, forecast whether an opponent will take "
        "the first controlled touch within two seconds under usual play. A stoppage or ball remaining free "
        "counts as no opponent touch. Use the same pre-button geometry as the team forecast. Leave an entire "
        "public match out and freeze for the separate fixtures. Report calibration both on general loose "
        "balls and on the actual stranded-forward switches. Require both prediction errors to beat the "
        "training frequency on the two fixture groups and slices before showing the estimates to Inkling."))
    results={}
    train=[]
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        games=[read(DATA/group/Path(p).name) for p in paths]
        rows=[dict(e,correct=e["outcome"]=="theirs") for g in games for e in g["ordinary"]]
        switches=[dict(g["special"],correct=g["special"]["outcome"]=="theirs") for g in games if g["special"]]
        seeds={g["seed"] for g in games}
        if group=="public":
            train=rows
            models={}
            for seed in seeds:
                other=[r for r in rows if r["seed"]!=seed]
                models[seed]=(fit(other),sum(r["correct"] for r in other)/len(other))
            frozen=fit(train)
            prior=sum(r["correct"] for r in train)/len(train)
            frozen_json(OUT/"model.json",dict(model=frozen,prior=prior))
        else:
            check(seeds.isdisjoint(r["seed"] for r in train),"Training fixture leaked into evaluation")
            models={s:(frozen,prior) for s in seeds}
        own={(r["seed"],r["tick"]):r["ours"] for r in read(DATA/(group+"-switch-forecasts.json"))}
        probabilities=[]
        for r in switches:
            rival=estimate(r["x"],models[r["seed"]][0])
            ours=own.pop((r["seed"],r["tick"]))
            # These are two binary models. Normalize only if rounding-free probabilities sum above one.
            scale=max(1.,ours+rival)
            probabilities.append(dict(seed=r["seed"],tick=r["tick"],ours=ours/scale,theirs=rival/scale,
                                      neither=1-(rival+ours)/scale))
        check(not own,"Different switch opportunities for the two teams")
        save(OUT/(group+"-switch-forecasts.json"),probabilities)
        results[group]={}
        for label,items in (("all",rows),("first changed switch",switches)):
            q=grade(items,models)
            q["theirs"]=q.pop("ours")
            for b in q["bands"].values():
                b["theirs"]=b.pop("ours")
            results[group][label]=q
    passed=all(r["model"][metric]<r["constant"][metric] for g in results.values() for r in g.values()
               for metric in ("brier","log_loss"))
    save(OUT/"results.json",dict(groups=results,passed=passed))
    print(passed,[(g,r["first changed switch"]["model"]["brier"],r["first changed switch"]["constant"]["brier"])
                  for g,r in results.items()],flush=True)


if __name__=="__main__":
    main()
