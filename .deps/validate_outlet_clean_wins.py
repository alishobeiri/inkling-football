"""Test the pooled clean-win signal on eighty entirely new paired hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
from time import monotonic,sleep

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from confirm_outlet_each_reception import OUT as PRIOR
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as STUDY
from qualify_full_time_pass_value import compare,play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences

OUT=STUDY/"independent-eighty"


def plan():
    OUT.mkdir(exist_ok=True)
    path=OUT/"design.json";base=SOURCE/"player";candidate=STUDY/"player"
    if not path.exists():
        used={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng=Random("Hard stochastic, validate the pooled per-reception passing signal on eighty new fixtures")
        picks=[]
        while len(picks)<80:
            n=rng.randrange(1000000,1900000000)
            if n not in used and n%2==len(picks)%2:
                used.add(n);picks.append(n)
        groups={k:[sorted(picks[i:i+20]),sorted(picks[i+20:i+40])] for k,i in (("first",0),("second",40))}
        frozen_json(path,dict(groups=groups,profiles=[file_hash(p/"features.json") for p in (base,candidate)],
            prior="The earlier two fresh sets had equal total wins, eight extra clean wins and seven fewer concessions. One of those sets lost two wins. The original two-set criterion failed, and its result stands separately.",
            method="Freeze the same two profiles. Play all eighty newly drawn hard seeds in both arms, balanced by kickoff. Evaluate the eighty as one prospective test regardless of how either half turns out. Promote only if the new eighty yield at least as many wins and goals scored, strictly more clean wins, and strictly fewer goals conceded. Require at least as many wins and goals scored and strictly more clean wins and fewer concessions over all 160 fresh pairs as well. Report paired match-bootstrap uncertainty and all component scores. Exclude the original forty archive seeds from these tests."))
    spec=read(path)
    assert spec["profiles"]==[file_hash(p/"features.json") for p in (base,candidate)]
    return spec["groups"],base,candidate


def preferred(totals):
    a,b=totals["current"],totals["value"]
    return (b["wins"]>=a["wins"] and b["goals_for"]>=a["goals_for"] and b["goals_against"]<a["goals_against"]
            and b["clean_wins"]>a["clean_wins"])


def main():
    groups,base,candidate=plan()
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(play,group,arm,p,seeds,OUT) for group,seeds in groups.items() for arm,p in (("current",base),("value",candidate))]
        for job in jobs:job.result()
    pairs=[]
    for group,seeds in groups.items():
        compare(group,seeds,OUT,OUT);pairs.extend(read(OUT/(group+".json"))["pairs"])
    deadline=monotonic()+900
    while not (PRIOR/"decision.json").is_file():
        if monotonic()>deadline:raise TimeoutError("Original independent assessment is incomplete")
        sleep(3)
    older=read(STUDY/"confirmation.json")["pairs"]+read(PRIOR/"fresh.json")["pairs"]
    assert len({r["seed"] for r in pairs+older})==160
    totals={k:score_totals([r[k] for r in pairs]) for k in ("current","value")}
    all_totals={k:score_totals([r[k] for r in pairs+older]) for k in totals}
    promoted=preferred(totals) and preferred(all_totals)
    report=dict(promoted=promoted,prospective_80=totals,all_fresh_160=all_totals,
        paired_uncertainty=differences([dict(current=r["current"],early_pass=r["value"]) for r in pairs]),
        pooled_paired_uncertainty=differences([dict(current=r["current"],early_pass=r["value"]) for r in pairs+older]))
    frozen_json(OUT/"decision.json",report)
    ledger=read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (base,candidate)
    if promoted:
        ledger.update(player=str(candidate.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(candidate/"features.json"),selected="Check the onside forward outlet on each carrier's possession",
                      paired_report=str((OUT/"decision.json").relative_to(LEDGER)),
                      reason="Scored at least as many goals and wins with more clean wins and fewer concessions over an independent eighty and all 160 fresh hard fixtures.")
    ledger["latest_outlet_validation"]=str((OUT/"decision.json").relative_to(LEDGER));save(LEDGER/"selection.json",ledger)
    print(report,flush=True)


if __name__=="__main__":main()
