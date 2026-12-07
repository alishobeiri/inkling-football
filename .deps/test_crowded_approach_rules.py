"""Learn one simple movement recommendation and score Inkling's actual replies to it."""
import json
import sys

from compare_clean_defenses import frozen_json
from fit_crowded_action_value import total
from learn_crowded_movement import OUT as FORKS
from match_store import save
from score_crowded_run_prompt import OUT as HOSTED

OUT=FORKS/"approach-rules"


def predicates(x):
    closer=x["alternative_to_ball"]>x["original_to_ball"]
    return {"running_away": x["original_to_ball"]<0 and closer,
            "better_route": closer and x["alternative_to_ball"]>0,
            "already_goal_side": x["goal_side_m"]>.5,
            "beyond_ball": x["goal_side_m"]<-.5,
            "near_own_goal":x["goal_line_m"]<25,
            "near_goal_and_better_route":x["goal_line_m"]<25 and closer,
            "rival_nearer":x["opponent_gap"]<x["gap"],
            "central_contest":x["centrality_m"]<=22}


def cases(group):
    assert (FORKS/(group+".json")).is_file()
    return [r for p in sorted((FORKS/group).glob("seed*.json")) for r in json.loads(p.read_text())["records"]]


def evaluate(rows,name,answers=None):
    use=[bool(predicates(r["x"])[name] and (answers is None or answers[(r["seed"],r["tick"])]==r["inside"])) for r in rows]
    return total(rows,use)


def replies(group):
    return {(int(p.stem[6:]),r["tick"]):r["reply"] for p in (HOSTED/group).glob("match*.json") for r in json.loads(p.read_text())}


def passes(candidate,usual):
    return candidate["gain"]>0 and candidate["ga"]<=usual["ga"] and candidate["changes"]>=12 and candidate["changed_games"]>=6


def main(group):
    OUT.mkdir(exist_ok=True)
    train=cases("train")
    rules=list(predicates(train[0]["x"]))
    frozen_json(OUT/"design.json",dict(rules=rules,method="Fit one of eight physical conditions on 30-second paired goal difference from training rollouts. Select the highest net-goal improvement with no extra goals conceded, at least twelve changes across six games. Use that condition to offer the revised two-run prompt. Require the actual hosted choices to meet the same goal threshold on both the separate tuning and held samples."))
    baseline=total(train,[False]*len(train));all_scores={rule:evaluate(train,rule) for rule in rules}
    good=[r for r in rules if passes(all_scores[r],baseline)]
    selected=max(good,key=lambda r:(all_scores[r]["gain"],-all_scores[r]["ga"],all_scores[r]["secure"])) if good else None
    frozen_json(OUT/"selection.json",dict(selected=selected,train_baseline=baseline,scores=all_scores))
    if group=="held" and not json.loads((OUT/"tune.json").read_text())["passed"]:return
    rows=cases(group);usual=total(rows,[False]*len(rows))
    chosen=evaluate(rows,selected,replies(group)) if selected else None
    result=dict(selected=selected,n=len(rows),usual=usual,hosted=chosen,passed=bool(chosen and passes(chosen,usual)))
    save(OUT/(group+".json"),result);print(json.dumps(result),flush=True)


if __name__=="__main__":main(sys.argv[1])
