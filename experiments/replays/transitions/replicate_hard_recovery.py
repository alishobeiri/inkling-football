"""Independently check the gain in goals and wins against the small drop in clean wins."""
from concurrent.futures import ThreadPoolExecutor
from random import Random

from audit_pre_receipt_motion import SOURCE
from coach_defensive_examples import wait_for
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as FIRST,assess,profile
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences

OUT=FIRST/"independent-eighty"


def summarize(pairs):
    return {a:score_totals([r[a] for r in pairs]) for a in ("current","candidate")}


def successful(totals):
    a,b=totals.values()
    return (b["wins"]>=a["wins"] and b["goals_for"]>=a["goals_for"] and
            b["goals_against"]<a["goals_against"] and b["clean_wins"]>a["clean_wins"])


def plan():
    OUT.mkdir(exist_ok=True)
    original=read(FIRST/"design.json");a=original["groups"]["second"]
    spec=OUT/"design.json"
    if not spec.exists():
        used={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        assert not set(sum(a,[])).intersection(used)
        used.update(sum(a,[]));rng=Random("Independent additional hard validation of turnover recovery movement")
        b=[]
        while len(b)<40:
            n=rng.randrange(10**6,1900000000)
            if n not in used and n%2==len(b)%2:
                used.add(n);b.append(n)
        frozen_json(spec,dict(groups=dict(first=a,second=[sorted(b[:20]),sorted(b[20:])]),
            profiles=[file_hash(profile(k)/"features.json") for k in ("current","factual")],
            prior="The first forty had 29 rather than 27 wins, GF 94 rather than 91, GA 29 rather than 31, and 15 rather than 16 clean wins. This missed the original clean-win criterion. No second-set outcomes have been seen.",
            method="Use all eighty as one prospective matched test, regardless of the result in either half. To promote require at least as many wins and goals scored with strictly fewer conceded and strictly more clean wins both in these eighty and across all 120 distinct pairs. Preserve the original failed assessment. Report paired match-bootstrap intervals and the results on each 40."))
    design=read(spec)
    assert design["profiles"]==[file_hash(profile(k)/"features.json") for k in ("current","factual")]
    return design["groups"]


def main():
    cohorts=plan()
    wait_for(FIRST/"decision.json")
    orig=read(FIRST/"first-factual.json")
    assert not orig["passed"] and read(FIRST/"decision.json")["selected"] is None
    assert orig["totals"]["current"]["clean_wins"]==16 and orig["totals"]["candidate"]["wins"]==29
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(play,stage,arm,profile(arm),blocks,OUT)
              for stage,blocks in cohorts.items() for arm in ("current","factual")]
        for job in jobs:job.result()
    pairs=[]
    for stage,blocks in cohorts.items():
        pairs.extend(assess(stage,"factual",blocks,OUT)["pairs"])
    combined=orig["pairs"]+pairs
    assert len(set(r["seed"] for r in combined))==len(combined)==120
    new,all_matches=summarize(pairs),summarize(combined)
    promoted=successful(new) and successful(all_matches)
    def interval(items):
        return differences([dict(current=r["current"],early_pass=r["candidate"]) for r in items])
    result=dict(promoted=promoted,prospective_80=new,all_120=all_matches,
                prospective_intervals=interval(pairs),all_intervals=interval(combined))
    frozen_json(OUT/"decision.json",result)
    ledger=read(LEDGER/"selection.json");dest=profile("factual")
    assert LEDGER/ledger["player"] in (SOURCE/"player",dest)
    if promoted:
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str((SOURCE/"player").relative_to(LEDGER)),
            feature_sha256=file_hash(dest/"features.json"),selected="Defensive recovery examples from hard opponents",
            reason="Fewer goals conceded and more clean wins with at least equal wins and goals scored both on 80 independent paired hard fixtures and all 120 pairs.",
            paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_defensive_recovery_validation"]=str((OUT/"decision.json").relative_to(LEDGER));save(LEDGER/"selection.json",ledger)
    print(result,flush=True)


if __name__=="__main__":main()
