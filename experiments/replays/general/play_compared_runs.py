"""Qualify the hosted two-path prompt that improved goal difference in responsive held-out rollouts."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import OUT as STUDY, LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read, run_arm, assess
from qualify_inkling import file_hash
from score_crowded_run_prompt import OUT as RANK

OUT=RANK/"full-matches"
STARTS={"screen":19585,"repeat":19625}


def prepare():
    held=read(RANK/"decision.json")
    assert held["qualified"] and held["selected"]=="all"
    OUT.mkdir(exist_ok=True)
    manifest=OUT/"design.json"
    base=LEDGER/(read(manifest)["incumbent"] if manifest.exists() else read(LEDGER/"selection.json")["player"])
    frozen_json(manifest,dict(incumbent=str(base.relative_to(LEDGER)),feature_sha256=file_hash(base/"features.json"),
        held_replay=str((RANK/"decision.json").relative_to(LEDGER)),seeds={g:list(range(s,s+40)) for g,s in STARTS.items()},
        method="On a possible own-half crowded regain, compare the planned next button and the goal-side approach using each projected 0.3-second ball gap and goal-side offset. Inkling can always keep the original choice. All subsequent decisions respond to the actual match. Require no fewer wins or clean wins, no more concessions, and at least 95 percent of goals scored. Require at least one strict improvement in wins, clean wins or goals allowed. Repeat independently on forty further hard fixtures before promotion."))
    dest=OUT/"player";dest.mkdir(exist_ok=True);config=read(base/"features.json")
    model=read(STUDY/"warning.json")
    config["lead_contact"]["crowded_warning"]=dict(model=dict(heads={k:model["heads"][k] for k in ("early","brief")},
        thresholds=model["thresholds"]),approaches=["inside"],compare_runs=True,system=read(RANK/"design.json")["system"])
    frozen_json(dest/"features.json",config)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(base/n,dest/n)
        assert file_hash(dest/n)==file_hash(base/n)
    return {"current":base,"warning":dest}


def stage(name,players):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run_arm,name,a,p,OUT,STARTS) for a,p in players.items()]
        for j in jobs:j.result()
    return assess(name,OUT,STARTS)


def main():
    players=prepare();screen=stage("screen",players)
    repeat=stage("repeat",players) if screen["passed"] else None
    promote=bool(repeat and repeat["passed"])
    current=read(LEDGER/"selection.json")
    assert (LEDGER/current["player"]).resolve() in {p.resolve() for p in players.values()}
    result=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,promoted=promote,
                changed_matches=screen["changed_matches"],choices=screen["choices"])
    if repeat:
        result["pooled"]={a:score_totals(screen["scores"][a]+repeat["scores"][a]) for a in players}
    frozen_json(OUT/"decision.json",result)
    if promote:
        p=players["warning"];current.update(player=str(p.relative_to(LEDGER)),
            prior_player=str(players["current"].relative_to(LEDGER)),selected="Compare the two projected defensive runs",
            reason="Improved clean full-match performance in two independent paired hard fixture sets.",
            feature_sha256=file_hash(p/"features.json"),paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    current["latest_assessment"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",current);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
