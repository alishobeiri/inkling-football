"""Report the paired offside and clean-win results from complete and verified medium matches."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from match_store import save
from test_progressive_onside_outlet import OUT

ARMS={"turn_first":"keep-aim-through-contact","tap_first":"tap-before-turning","two_goal_lead":"tap-before-turning/two-goal-lead"}


def summarize(name,folder,stage):
    root=folder/"full-matches"/stage;d=json.loads(root.with_suffix(".json").read_text())
    scores=d["scores"];p=d["passing"]
    seeds=json.loads((root.parent/"design.json").read_text())["seeds"][stage]
    diffs=[]; by={}
    for arm in ("usual","outlet"):
        refs=sorted(root.joinpath("referee").glob(f"medium-{arm}-match-*.json"));assert len(refs)==len(seeds)==20
        checks=json.loads((root/(arm+"-verified.json")).read_text())
        assert {r["seed"] for r in checks}==set(seeds) and all(r["verified_decisions"]==3001 for r in checks)
        a=scores[arm];s=p[arm];by[arm]=dict(**{k:a[k] for k in ("wins","draws","losses","clean_wins","goals_for","goals_against")},
                **{k:s[k] for k in ("offsides","completed","pass_requests","completion_pct","mean_spell_s","share_pct")})
        by[arm]["independently_replayed_actions"]=sum(r["verified_decisions"] for r in checks)
        assert all(r["score"]==a["scores"][seeds.index(r["seed"])] for r in checks)
    for j,seed in enumerate(seeds):
        vals=[]
        for arm in ("usual","outlet"):
            a,b=scores[arm]["scores"][j]
            record=json.loads((root/"referee"/f"medium-{arm}-match-{seed}.json").read_text())
            assert record["seed"]==seed and all(e["awarded_to"] is not None for e in record["offsides"])
            vals.append(np.array([sum(e["awarded_to"]==1 for e in record["offsides"]),int(a>b and b==0),a,b]))
        diffs.append(vals[1]-vals[0])
    x=np.array(diffs)
    assert x[:,0].sum()==p["outlet"]["offsides"]-p["usual"]["offsides"]
    rng=np.random.default_rng(7250);boot=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    deltas={k:dict(mean=float(x[:,i].mean()),paired_bootstrap_95=np.round(np.quantile(boot[:,i],[.025,.975]),3).tolist(),
            fixtures_lower=int((x[:,i]<0).sum()),fixtures_higher=int((x[:,i]>0).sum())) for i,k in enumerate(("offsides","clean_win","goals_for","goals_against"))}
    return dict(method=name,stage=stage,seeds=seeds,compared=by,delta_per_match=deltas,distinct_matches_changed=len(d["changes"]),natural_choices=d["choices"],passed=d["passed"])


def main():
    records=[]
    for name,slug in ARMS.items():
        folder=OUT/slug
        for stage in ("development","confirmation"):
            q=folder/"full-matches"/stage
            if (q/"usual-verified.json").exists() and (q/"outlet-verified.json").exists():
                records.append(summarize(name,folder,stage))
    mech={}
    for mode in ("usual","tap_then_aim","aim_then_tap","settle_then_tap"):
        c=Counter()
        for stage in ("archive_a","archive_b"):
            c+=Counter(json.loads((OUT/"delivery-mechanics"/(stage+".json")).read_text())["counts"][mode])
        mech[mode]=c
    save(OUT/"comparison.json",dict(full_matches=records,archive_mechanics=dict(positions=252,outcomes=mech),
        replay_video="keep-aim-through-contact/onside-pass-to-number-2.mp4",
        method="The full matches use the hosted Inkling model for every action. Each comparison uses identical native medium seeds. The two prompt variants share the same baseline fixtures. Offside is counted at the referee restart, and possession share counts explicitly owned open-play ticks. The 252 archived positions are separate controlled simulator diagnostics on earlier policies."))
    print([(r["method"],r["stage"],r["passed"]) for r in records],flush=True)


if __name__=="__main__":main()
