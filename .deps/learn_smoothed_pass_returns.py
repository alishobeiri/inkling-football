"""Reduce single-game return variance using the score and field reached after thirty seconds."""
import numpy as np

from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from finish_forward_pass_returns import OUT as ROLLS
from forecast_remaining_hard_goals import OUT as STATE,projected_end
from match_store import save
from play_crowded_warning import read
from rank_passes_at_full_time import OUT as DIRECT,WEIGHTS,fit,improves,metrics,predict
from verify_thirty_second_states import OUT as SNAPSHOTS

OUT=ROLLS/"smoothed-match-value"


def main(design=False, model_only=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Estimate final score separately from each actual 30-second continuation using the independently trained remaining-goals model. Select between its field and clock versions per outcome on the older tuning fixtures only. Train a second action value with targets equal parts observed terminal return and predicted terminal return at 30 seconds. Keep the same train/tune/holdout/replication split, fixture weights, regularizations, cutoffs and four full-match outcome criteria as the pure terminal estimator. Do not use any post-decision information as model input. Compare the numerical action rankings and accuracy of the smoothed return target with final paired goals."))
    if design:return
    by_seed={int(p.stem[6:]):(g,p.name.replace("match-","seed-")) for g,ps in groups().items() for p in ps}
    models=read(STATE/"model.json");stats=read(STATE/"report.json")["tune"]
    mask=np.array(stats["field"])<np.array(stats["clock"])
    def estimate(s):return np.where(mask,projected_end(s,models["field"]),projected_end(s,models["clock"]))
    def prepare(rows):
        cache={};result=[]
        for r in rows:
            seed=r["seed"];g,n=by_seed[seed]
            if seed not in cache:cache[seed]=read(SNAPSHOTS/g/n)
            pair=cache[seed][str(r["tick"])]
            prior=estimate(pair["loft"])-estimate(pair["current"])
            smoothed=.5*np.array(r["delta"])+.5*prior
            result.append(dict(r,surrogate=prior.tolist(),smoothed=smoothed.tolist()))
        return result
    stages=("train","tune") if model_only else ("train","tune","held","replication")
    data={k:prepare(read(DIRECT/(k+"-examples.json"))) for k in stages}
    train=[dict(r,delta=r["smoothed"]) for r in data["train"]];options=[]
    for reg in (10,40,120):
        head=fit(train,reg)
        v=predict([r["x"] for r in data["tune"]],head)@WEIGHTS
        for cut in (0,.4,.8):
            s=metrics(data["tune"],v>=cut);options.append((improves(s),s["utility_per_fixture"],reg,cut,head,s))
    ok,_,reg,cut,head,tuned=max(options,key=lambda z:(z[0],z[1],z[2],z[3]))
    frozen_json(OUT/"model.json",dict(head=head,cut=cut,l2=reg,tuning_qualified=bool(ok),tuning=tuned,field_outcomes=mask.tolist()))
    if model_only:return
    reports={}
    for k,rs in data.items():
        table=metrics(rs,predict([r["x"] for r in rs],head)@WEIGHTS>=cut)
        observed=np.array([r["delta"] for r in rs]);prior=np.array([r["surrogate"] for r in rs]);short=np.array([r["short_delta"] for r in rs])
        margin=observed[:,0]-observed[:,1]
        reports[k]=dict(rule=table,passed=bool(ok and improves(table)),short_margin_error=float(np.abs(margin-short[:,0]+short[:,1]).mean()),
            bootstrapped_margin_error=float(np.abs(margin-prior[:,0]+prior[:,1]).mean()))
    save(OUT/"report.json",reports);print("Tuning qualified",ok,"regularization",reg,"cutoff",cut,flush=True)
    for k,r in reports.items():print(k,r["rule"],r["passed"],flush=True)


if __name__=="__main__":
    import sys
    main("--design" in sys.argv,"--model-only" in sys.argv)
