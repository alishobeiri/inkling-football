"""Test pitch-dependent scoring and concession corrections on disjoint full Hard matches."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from hard_evals import check, identity, read, signature
from map_the_current_hard_pitch_value import MODEL, NX, OUT as MAP, matches, scan
from match_store import save
from replay_box_entry_choices import fixtures


OUT = MODEL / "incumbent-pitch-calibration"
STRATEGIES = ("global", "possession", "possession_and_depth")
DEPTH = np.array([0,0,1,1,1,2,2,2,3,3])


def rates(counts, mode, prior):
    all_pred = counts[...,1:3]
    all_obs = counts[...,3:5]
    global_rate = (all_obs.sum(axis=(0,1,2)) + 1) / (all_pred.sum(axis=(0,1,2)) + 1)
    result = np.ones((2,1,NX,2)) * global_rate
    if mode == "global":
        return result
    for side in (0,1):
        pred, obs = all_pred[side].sum(axis=0), all_obs[side].sum(axis=0)
        possession_rate = (obs.sum(axis=0) + prior*global_rate)/(pred.sum(axis=0)+prior)
        result[side] = possession_rate
        if mode == "possession_and_depth":
            for depth in np.unique(DEPTH):
                region = DEPTH==depth
                result[side,0,region] = (obs[region].sum(axis=0)+prior*possession_rate)/(pred[region].sum(axis=0)+prior)
    return result


def difference(counts, factors):
    # For a common multiplier in each cell, these sums give the exact change in per-state Poisson loss.
    return (counts[...,1:3]*(factors-1) - counts[...,3:5]*np.log(factors)).sum(axis=(-4,-3,-2))


def main():
    OUT.mkdir(exist_ok=True)
    jobs = matches()
    fs = fixtures()
    held = {seed for _,seed,_ in jobs}
    fs = {"fit":[p for k in ("train","tune","archived") for p in fs[k] if int(p.stem[6:]) not in held],
          "public":fs["public"]}
    fit_seeds, tune_seeds = ({int(p.stem[6:]) for p in fs[k]} for k in ("fit","public"))
    check(len(fit_seeds)==129 and len(tune_seeds)==40 and not fit_seeds & tune_seeds
          and not (fit_seeds | tune_seeds) & held, "Match overlap in pitch calibration")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(MAP),
        method="Fit multiplicative corrections on 129 development games, choose shrinkage on forty other "
        "games by joint Poisson loss, then refit on all 169. Exclude all 320 displayed seeds before fitting. "
        "Compare goals for and against to the raw "
        "28-second value and to one factor per end. Use the 320 separately played matches from the displayed "
        "pitch map. Their aggregate map was inspected, so this is exploratory. Estimate paired uncertainty "
        "by resampling whole matches. Advance only if both scoring and concession prediction beat raw and "
        "the global correction in total held-out loss. This does not verify any new policy."))
    current = identity(jobs[0][0])
    with ProcessPoolExecutor(4) as pool:
        sums = {}
        for group in ("fit","public"):
            ts = []
            for p in fs[group]:
                check(identity(p.parent)==current,"Different player in calibration")
                proof = read(p.parent/"verified-decisions.json")
                seed = int(p.stem[6:])
                score = next(r["score"] for r in proof if r["seed"]==seed)
                ts.append((p.parent,seed,score))
            sums[group] = np.sum(list(pool.map(scan,ts)),axis=0)
        select = {mode:min((15,60,240),key=lambda prior:float(difference(sums["public"],rates(sums["fit"],mode,prior)).sum()))
                  for mode in STRATEGIES}
        candidates = {k:rates(sums["fit"]+sums["public"],k,select[k]) for k in select}
        chosen = min(STRATEGIES[1:], key=lambda k:float(difference(sums["public"],rates(sums["fit"],k,select[k])).sum()))
        save(OUT/"fitted.json",dict(selected=chosen,shrinkage=select,multiplier={k:v.tolist() for k,v in candidates.items()}))
        samples = np.stack(list(pool.map(scan,jobs)))
    check(np.allclose(samples.sum(axis=0),read(MAP)["totals"]), "Calibration scores a different set of positions")
    rng = np.random.default_rng(274803)
    draw = rng.integers(len(samples),size=(2000,len(samples)))
    n = samples[...,0].sum(axis=(1,2,3))
    candidate = difference(samples,candidates[chosen])
    results = {}
    for name, ref in (("raw",np.zeros_like(candidate)),("global",difference(samples,candidates["global"]))):
        paired = candidate-ref
        draws = paired[draw].sum(axis=1)/n[draw].sum(axis=1)[:,None]
        results[name] = dict(change= (paired.sum(axis=0)/n.sum()).tolist(),
                             match_bootstrap_95=np.quantile(draws,[.025,.975],axis=0).tolist())
    keep = all(max(m["change"])<0 for m in results.values())
    save(OUT/"report.json",dict(matches=len(samples),states=int(n.sum()),exploratory=True,selected=chosen,
                                scoring_and_concession_loss=results,test_in_actions=keep))
    print(chosen,results,keep,flush=True)


if __name__=="__main__":
    main()
