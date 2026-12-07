"""Learn a first movement button from all eight native directions tried at identical close duels."""
from collections import Counter
import json

import numpy as np

from audit_running_balls import fixtures as archives
from branch_box_approach import CACHE, OUT as BOX, PARENT, ROOT, cohort, groups
from carrier_turn import button_inputs
from evaluate_inkling import DecisionCache
from match_store import save
from tactical_context import KEYS

OUT = BOX/"defender-turn"


def arrays(cases):
    x = np.array([[button_inputs(k,c["motion"]) for k in KEYS] for c in cases])
    ga = np.array([[c["outcomes"]["usual"]["ga"]-c["outcomes"][k]["ga"] for k in KEYS] for c in cases])
    gf = np.array([[c["outcomes"][k]["gf"]-c["outcomes"]["usual"]["gf"] for k in KEYS] for c in cases])
    return x, ga, gf


def design(x, params):
    z = np.clip((x-params["mean"])/params["scale"],-5,5)
    curve = np.maximum(0,z@params["projection"]+params["offset"])
    return np.concatenate((np.ones((*z.shape[:-1],1)),z,curve),axis=-1)


def train(x,y,penalty):
    rng = np.random.default_rng(47385)
    flat = x.reshape(-1,x.shape[-1])
    d = x.shape[-1]
    model = dict(mean=flat.mean(0),scale=flat.std(0).clip(.05),
                 projection=rng.standard_normal((d,64))/np.sqrt(d),offset=rng.uniform(-1,1,64))
    z = design(flat,model)
    model["weights"] = np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]), z.T@y.flatten())
    return model


def stats(cases,pred,margin):
    tally = Counter()
    for c,scores in zip(cases,pred,strict=True):
        best = int(scores.argmax())
        chosen = KEYS[best] if scores[best]>=margin else "usual"
        base, v = c["outcomes"]["usual"], c["outcomes"][chosen]
        tally.update(positions=1,intervened=chosen not in ("usual",c["observed"]),
                     ga=v["ga"],gf=v["gf"],base_ga=base["ga"],base_gf=base["gf"],
                     attack=v["original_attack_goal"],base_attack=base["original_attack_goal"],
                     regains=v["regain"] is not None,base_regains=base["regain"] is not None)
    return tally


def favorable(r, cases, saved):
    return (r["intervened"] >= cases and r["base_ga"]-r["ga"] >= saved and r["gf"] >= r["base_gf"]
            and r["attack"] <= r["base_attack"])


def physical_range(cases):
    base = [c["outcomes"]["usual"]["ga"] for c in cases]
    counts = [[c["outcomes"][k]["ga"] for k in KEYS] for c in cases]
    return dict(matches_with_duels=len({c["seed"] for c in cases}),duels=len(cases),conceded=sum(base),
                concessions_avoidable_in_at_least_one_branch=sum(max(0,a-min(v)) for a,v in zip(base,counts)),
                scoreless_defensive_windows=sum(a==0 for a in base),
                scoreless_windows_that_concede_with_some_direction=sum(a==0 and max(v)>0 for a,v in zip(base,counts)),
                expected_conceded_uniform_direction=sum(sum(v)/len(v) for v in counts))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    train_paths = archives()
    test_paths = groups()["test"]
    assert len({p.name for p in train_paths+test_paths}) == len(train_paths)+len(test_paths)
    save(OUT/"design.json",dict(training=[str(p) for p in train_paths], reserved=[str(p) for p in test_paths],
        method="From the same close duel, try all eight first directions separately and replay the original "
               "button. Every subsequent action comes from the original hosted decision policy. Learn relative "
               "ten-second goal outcomes with ridge regression and nonlinear motion features. Compare five "
               "match-disjoint training folds. Require two fewer concessions on at least 30 altered openings, "
               "at least as many goals for, and no more original-attack goals. Freeze the best result and "
               "require the same direction on the 60 reserved fixtures with at least 15 actions and one goal saved."))
    cache = DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        cases = cohort(train_paths,"train",cache,turns=True)
        x,ga,gf = arrays(cases)
        save(OUT/"physical-range.json",dict(matches=len(train_paths),**physical_range(cases)))
        seed_fold = {s:k%5 for k,s in enumerate(sorted({c["seed"] for c in cases}))}
        fold = np.array([seed_fold[c["seed"]] for c in cases])
        options = []
        target = 1.5*ga+gf
        for penalty in (20,100,500):
            pred = np.empty_like(ga,dtype=float)
            for k in range(5):
                use = fold!=k
                model = train(x[use],target[use],penalty)
                pred[~use] = design(x[~use],model)@model["weights"]
            for margin in (.03,.08,.15):
                options.append(dict(penalty=penalty,margin=margin,result=stats(cases,pred,margin)))
        save(OUT/"cross-validated.json",options)
        valid = [o for o in options if favorable(o["result"],30,2)]
        if not valid:
            save(OUT/"decision.json",dict(stopped="training folds"))
            print("Stopped on training folds",len(cases),flush=True)
            return
        o = max(valid,key=lambda a:(a["result"]["base_ga"]-a["result"]["ga"],a["result"]["gf"],a["penalty"]))
        model = train(x,target,o["penalty"])
        np.savez_compressed(OUT/"movement.npz",**model)
        save(OUT/"selected.json",o)
        print("selected",o,flush=True)
        test = cohort(test_paths,"test",cache,turns=True)
        xx,_,_ = arrays(test)
        result = stats(test,design(xx,model)@model["weights"],o["margin"])
        save(OUT/"decision.json",dict(reserved=result,advance=favorable(result,15,1)))
        print("reserved",result,flush=True)
    finally:
        cache.db.close()


if __name__ == "__main__":
    main()
