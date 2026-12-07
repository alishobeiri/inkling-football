"""Publish the independent paired result and the reproducible player selected by it."""
import json
import sys
from pathlib import Path

from collect_hard_defense_rl import OUT as ROOT
from match_store import save
from qualify_inkling import file_hash
from replicate_scoreless_build_out import OUT as REPEAT, GROUPS as NEW
from report_build_out_results import paired_interval
from test_receipt_outlet_matches import STUDY,player
from test_scoreless_build_out import OUT as FIRST,GROUPS as ORIGINAL


def read(path):
    return json.loads(path.read_text())


def audit():
    decision=read(REPEAT/"decision.json")
    result={"usual":[],"build":[]}
    seeds=[];usage={}
    for study,cohorts in ((FIRST,ORIGINAL),(REPEAT,NEW)):
        r=read(study/"results.json")
        usage[study.name]=r["usage"]
        for g,ss in cohorts.items():
            seeds.extend(ss)
            for m in result:
                verified=read(study/g/m/"verified-decisions.json")
                assert {e["seed"] for e in verified}==set(ss)
                assert sum(e["verified_decisions"] for e in verified)==3001*len(ss)
                result[m].extend(read(study/g/m/"summary.json")["scores"])
    assert len(seeds)==len(set(seeds))==80
    def win(gf,ga):return int(gf>ga)
    def clean(gf,ga):return int(gf>0 and ga==0)
    intervals={}
    for name,metric in (("win_fraction",win),("clean_win_fraction",clean),("goals_against_per_match",lambda gf,ga:ga)):
        deltas=[metric(*b)-metric(*a) for a,b in zip(result["usual"],result["build"],strict=True)]
        intervals[name]=paired_interval(deltas)
    scores=dict(seeds=seeds,scores=result,usage=usage,paired_intervals=intervals)
    save(REPEAT/"diagnostics.json",scores)
    incumbent=player("usual")
    candidate=FIRST/"player"
    passed=decision["replicated_and_selected"]
    selected=candidate if passed else incumbent
    parent=ROOT/"selection.json"
    ledger=read(parent)
    if ledger["feature_sha256"] not in (file_hash(incumbent/"features.json"),file_hash(candidate/"features.json")):
        raise RuntimeError("A different incumbent was selected during these matches")
    entry=dict(outcome="selected" if passed else "incumbent retained",player=str(selected.relative_to(ROOT)),
               first_forty=str((FIRST/"results.json").relative_to(ROOT)),independent_repeat=str((REPEAT/"decision.json").relative_to(ROOT)),
               defensive_comparison="turnover-duel/hosted-cover/screen.json",pooled=decision["pooled"],paired_intervals=intervals)
    if passed:
        ledger.update(selected="scoreless build-out with named receivers and the trailing defensive specialist",
                      player=str(candidate.relative_to(ROOT)),feature_sha256=file_hash(candidate/"features.json"),
                      reason="Selected after two successive forty-fixture comparisons on fresh hard seeds, using goals scored, "
                             "goals conceded, wins and clean wins. The build-out choice is made at the first qualifying 0-0 outlet.",
                      prior_player=str(incumbent.relative_to(ROOT)),paired_report=entry["independent_repeat"],
                      next_target="Reduce own-half turnovers that precede concessions, particularly after opening the scoring.")
    ledger["latest_passing_evaluation"]=entry
    save(parent,ledger)
    study=STUDY/"selection.json";outlet=read(study)
    outlet.update(scoreless_build_out=entry)
    if passed:
        outlet.update(selected="scoreless build-out",player=entry["player"],feature_sha256=ledger["feature_sha256"])
    save(study,outlet)
    print(json.dumps(entry))


if __name__=="__main__":
    if "--plot" in sys.argv:
        from report_build_out_results import plot
        plot(read(REPEAT/"diagnostics.json"),REPEAT)
    else:
        audit()
