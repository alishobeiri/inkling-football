"""Test transfer to full matches when a marking distance helps an independent replay cohort."""
from pathlib import Path
import json

from compare_clean_defenses import frozen_json
from compare_numeric_pass_roles import qualifies
from compare_regain_first_headings import run
from match_store import save
from test_mark_free_kick_receiver import OUT as MARK, player

OUT=MARK/"full-match-transfer"
SEEDS={"development":list(range(18625,18645)),"confirmation":list(range(18645,18665))}


def main():
    results={name:json.loads((MARK/(name+".json")).read_text()) for name in ("comparison","replication")}
    primary=json.loads((MARK/"branch-decision.json").read_text())["selected"]
    base=[results[g]["usual"]["goals"][1] for g in results]
    def relevant(mode):
        counts=[results[g][mode]["goals"][1] for g in results]
        return (mode!=primary and counts[1]<base[1] and sum(counts)<sum(base) and
                results["replication"][mode]["opponent_shot_8s"]<=results["replication"]["usual"]["opponent_shot_8s"])
    def rank(mode):
        return (results["replication"][mode]["goals"][1],
                sum(results[g][mode]["goals"][1] for g in results),results["replication"][mode]["opponent_shot_8s"])
    candidate=min((m for m in ("tight","screen") if relevant(m)),key=rank,default=None)
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(candidate=candidate,seeds=SEEDS,method=
        "Secondary hypothesis after inspecting the replay cohorts. The first comparison excluded the source "
        "fixtures containing all four known concessions. Independently compare a marking distance which "
        "reduced goals against on the other 20 fixtures and across the two unselected-window cohorts pooled. "
        "Exclude the four known concessions from that selection. This replay selection is exploratory. "
        "Freeze the player for twenty new paired full medium fixtures against its parent and the official "
        "incumbent. Require no loss of wins or clean wins, no additional goals against, at least 90% of "
        "scoring, and a strict gain in clean wins or goals against against both. Repeat on a second new "
        "set before official qualification."))
    if candidate is None:
        return
    for stage in SEEDS:
        run(stage,("usual",candidate,"official"),OUT,SEEDS,player)
        data=json.loads((OUT/(stage+".json")).read_text());scores=data["scores"]
        passed=bool(data["changes"][candidate]) and all(qualifies(scores[candidate],scores[m]) for m in ("usual","official"))
        save(OUT/(stage+"-against-both.json"),dict(candidate=candidate,passed=passed))
        if not passed:
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,result=qualification(OUT/"confirmation"/candidate,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=result))
    if result["passed"] and twenty_clean_wins(result["scores"]):
        path,result=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=result))


if __name__=="__main__":
    main()
