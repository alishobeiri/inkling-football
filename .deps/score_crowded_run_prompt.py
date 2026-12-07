"""Score the more explicit hosted movement prompt using paired responsive 30-second returns."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from crowded_regain import compared_runs
from evaluate_inkling import DecisionCache
from fit_crowded_action_value import total, estimate
from fit_crowded_regain_warning import OUT as STUDY, fixtures
from learn_crowded_movement import OUT as FORKS, openings
from match_store import load_match,save
from sampling_protocol import MENU_SUFFIX

OUT=FORKS/"hosted-planned-run-comparison"


def design():
    OUT.mkdir(exist_ok=True)
    system=("You control @ and defend the left goal. The planned button is the move you were about to make. "
        "Keep that button if its path reaches the ball first or screens the route to goal. "
        "If it would take you past the ball, take the goal-side approach when the ball remains reachable. "
        "Held direction describes your stride before the decision. Choose a displayed button."+MENU_SUFFIX)
    frozen_json(OUT/"design.json",dict(system=system,
        method="Compare both actual buttons against the same projected ball location. The original planned button can differ from the held heading. On tuning, evaluate the hosted choices at all sampled openings or only when the outcome estimator prefers the goal-side approach. Require positive 30-second goal difference gain and no extra concessions. At least twelve changed buttons in six games. Choose by goal gain, fewest concessions and then secure recoveries. Evaluate the selected variant once on held fixtures."))
    return system


def sample(group):
    system=design()
    src=fixtures()
    ps={"train":src["train"][:60],"tune":src["train"][60:90],"held":src["held"][40:]}[group]
    cfg=json.loads((STUDY/"warning.json").read_text())
    dest=OUT/group;dest.mkdir(exist_ok=True)
    cache=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    def one(p):
        d=dest/p.name
        if d.exists():return
        g=load_match(p);rows=g["decisions"];writes=[]
        for i,f,alt in openings(rows,g["seed"],cfg):
            key=rows[i]["reply"];text=compared_runs(rows[i]["state"],f,key,alt)
            reply=cache.choose(text,system)
            assert reply in (key,alt)
            writes.append(dict(tick=i,key=key,alt=alt,reply=reply))
        save(d,writes)
    try:
        with ThreadPoolExecutor(5) as pool:list(pool.map(one,ps))
    finally:cache.db.close()


def assess(group,mode,model):
    rs=[];changed=[]
    for p in sorted((OUT/group).glob("match*.json")):
        replies=json.loads(p.read_text())
        records=json.loads((FORKS/group/p.name.replace("match-","seed-")).read_text())["records"]
        for z,r in zip(replies,records,strict=True):
            assert (z["tick"],z["key"],z["alt"])==(r["tick"],r["usual"],r["inside"])
            rs.append(r);eligible=mode=="all" or (model and estimate(r,model)>model["cut"])
            changed.append(bool(eligible and z["reply"]==z["alt"]))
    main=total(rs,changed);usual=total(rs,[False]*len(rs))
    return dict(n=len(rs),usual=usual,hosted=main,passed=bool(main["gain"]>0 and main["ga"]<=usual["ga"] and main["changes"]>=12 and main["changed_games"]>=6))


def qualify(group):
    model=json.loads((FORKS/"estimator.json").read_text())["model"]
    selection=OUT/"tuned.json"
    if group=="tune":
        scores={mode:assess(group,mode,model) for mode in (("all","positive_value") if model else ("all",))}
        good=[mode for mode,g in scores.items() if g["passed"]]
        best=max(good,key=lambda k:(scores[k]["hosted"]["gain"],-scores[k]["hosted"]["ga"],scores[k]["hosted"]["secure"])) if good else None
        frozen_json(selection,dict(selected=best,scores=scores))
        print("Hosted menu tuning",best,scores,flush=True)
    else:
        mode=json.loads(selection.read_text())["selected"]
        result=assess(group,mode,model) if mode else None
        save(OUT/"decision.json",dict(selected=mode,held=result,qualified=bool(result and result["passed"])))
        print("Hosted menu validation",mode,result,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="sample":sample(sys.argv[2])
    else:qualify(sys.argv[2])
